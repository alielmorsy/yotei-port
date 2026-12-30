#include "graphics/host_gpu/renderer/passProbe.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "gpu_blit_shaders/gpu_pass_probe_data_spv.h"
#include "gpu_blit_shaders/gpu_pass_probe_spv.h"
#include "gpu_blit_shaders/gpu_pass_probe_volume_spv.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <filesystem>
#include <fmt/format.h>
#include <fstream>
#include <optional>
#include <string_view>
#include <system_error>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {
namespace {

// Record in gpu_pass_probe.comp. gpu_pass_probe_data.comp uses the lists differently, see there.
struct Record {
	uint32_t nans;
	uint32_t infs;
	uint32_t finite[4];
	uint32_t low[4];
	uint32_t high[4];
	float    sums[64][4];
};
constexpr uint64_t RecordStride    = 1280; // Any storage buffer alignment divides it.
constexpr uint32_t RecordsPerChunk = 1024;
constexpr uint64_t RecordChunkSize = RecordStride * RecordsPerChunk;
constexpr uint64_t DataSize        = 4096; // Of a buffer that is copied.
constexpr uint32_t DataPerChunk    = 1024;
constexpr uint32_t MaxDwords       = 32; // Of them in the file.
static_assert(sizeof(Record) <= RecordStride && RecordStride % 256 == 0);

// From the shader's keys, which are in the order of the floats, back to one.
constexpr float FromKey(uint32_t key) {
	return std::bit_cast<float>((key & 0x80000000u) != 0 ? key & 0x7fffffffu : ~key);
}
static_assert(FromKey(std::bit_cast<uint32_t>(1.5f) | 0x80000000u) == 1.5f &&
              FromKey(~std::bit_cast<uint32_t>(-1.5f)) == -1.5f &&
              ~std::bit_cast<uint32_t>(-2.0f) < ~std::bit_cast<uint32_t>(-1.5f));

constexpr bool IsBad(uint32_t bits) {
	return (bits & 0x7f800000u) == 0x7f800000u;
}

bool HasFloatValues(vk::Format format) {
	const std::string_view numeric = vk::componentNumericFormat(format, 0);
	return !numeric.empty() && !numeric.ends_with("INT");
}

vk::CommandBuffer Sync(const CommandBuffer& buffer) {
	return buffer.SyncAll(PerfDiag::ComputeBarrier::Command);
}

void DescribeRecord(std::string& line, const Record& record, uint32_t channels) {
	line += fmt::format(" nan={} inf={}", record.nans, record.infs);
	for (uint32_t i = 0; i < channels; ++i) {
		if (record.finite[i] == 0) {
			line += fmt::format(" {}[none finite]", "rgba"[i]);
			continue;
		}
		double sum = 0;
		for (const auto& part: record.sums) {
			sum += part[i];
		}
		line += fmt::format(" {}[min={:g} max={:g} mean={:g}]", "rgba"[i], FromKey(~record.low[i]),
		                    FromKey(record.high[i]), sum / record.finite[i]);
	}
	if (record.nans != 0 || record.infs != 0) {
		line += " <-- NaN/Inf";
	}
}

void DescribeCount(std::string& line, const Record& record, uint32_t dwords) {
	line += fmt::format(" | all of it: [{} of {} dwords not 0] nan={} inf={}", record.finite[1], dwords,
	                    record.nans, record.infs);
	if (record.finite[0] != 0) {
		line += fmt::format(" floats[min={:g} max={:g}]", FromKey(~record.low[0]), FromKey(record.high[0]));
	}
	line += fmt::format(" integers[min={:08x} max={:08x}]", ~record.low[1], record.high[1]);
}

void DescribeData(std::string& line, std::span<const uint32_t> words) {
	line += fmt::format(" [{} of {} dwords not 0]", words.size() - std::ranges::count(words, 0u), words.size());
	for (const auto word: words.first(std::min<size_t>(words.size(), MaxDwords))) {
		line += fmt::format(" {:g}/{:08x}", std::bit_cast<float>(word), word);
	}
	// Integers can look like one.
	if (std::ranges::any_of(words, IsBad)) {
		line += " <-- NaN/Inf";
	}
}

} // namespace

struct PassProbe::Frame {
	enum class Kind : uint8_t { Text, Image, Data };
	struct Item {
		std::string text;
		Kind        kind  = Kind::Text;
		uint32_t    index = 0; // Of the record or data.
		uint32_t    count = 0; // Channels or bytes.
		uint32_t    whole = 0; // Dwords of the range that the data begins, if it is longer,
		uint32_t    whole_index = 0; // and the record of all of them.
	};
	using Chunks = std::vector<std::unique_ptr<Buffer>>;

	uint64_t          number = 0;
	std::vector<Item> items;
	Chunks            records;
	Chunks            results; // Copies of the records for the CPU.
	Chunks            data;
	Chunks            pictures;
	std::vector<std::string> picture_names;
	uint32_t          record_count = 0;
	uint32_t          data_count   = 0;
};

PassProbe::PassProbe(RenderContext& context): m_context(context) {}

PassProbe::~PassProbe() {
	if (m_layout) {
		const auto device = m_context.GetGraphics().device;
		device.destroyPipeline(m_pipeline, nullptr);
		device.destroyPipeline(m_volume_pipeline, nullptr);
		device.destroyPipeline(m_data_pipeline, nullptr);
		device.destroyPipelineLayout(m_layout, nullptr);
		device.destroyDescriptorSetLayout(m_descriptors, nullptr);
	}
}

void PassProbe::Create() {
	const auto device  = m_context.GetGraphics().device;
	const auto binding = [](uint32_t index, vk::DescriptorType type) {
		return vk::DescriptorSetLayoutBinding {index, type, 1, vk::ShaderStageFlagBits::eCompute};
	};
	const std::array bindings {binding(0, vk::DescriptorType::eSampledImage),
	                           binding(1, vk::DescriptorType::eStorageBuffer),
	                           binding(2, vk::DescriptorType::eStorageBuffer)};
	const vk::DescriptorSetLayoutCreateInfo descriptors {
	    .flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
	    .bindingCount = static_cast<uint32_t>(bindings.size()),
	    .pBindings    = bindings.data()};
	RequireVulkanSuccess(device.createDescriptorSetLayout(&descriptors, nullptr, &m_descriptors),
	                     "create pass probe descriptor layout");
	// No push constants: those of a draw may be recorded already.
	const vk::PipelineLayoutCreateInfo layout {.setLayoutCount = 1, .pSetLayouts = &m_descriptors};
	RequireVulkanSuccess(device.createPipelineLayout(&layout, nullptr, &m_layout),
	                     "create pass probe pipeline layout");
	m_pipeline        = CreateComputePipeline(device, GPU_PASS_PROBE_SPV, m_layout,
	                                          "create pass probe pipeline");
	m_volume_pipeline = CreateComputePipeline(device, GPU_PASS_PROBE_VOLUME_SPV, m_layout,
	                                          "create pass probe volume pipeline");
	m_data_pipeline   = CreateComputePipeline(device, GPU_PASS_PROBE_DATA_SPV, m_layout,
	                                          "create pass probe data pipeline");
}

void PassProbe::NoteWrite(uint64_t serial) {
	std::erase_if(s_seen, [serial](const Seen& seen) { return seen[0] == serial; });
}

bool PassProbe::TakesCut() {
	if (s_recorded < 64) {
		return false;
	}
	s_recorded = 0;
	return true;
}

void PassProbe::EndFrame(uint64_t next) {
	if (m_cull) {
		if (!m_cull->NextFrame()) {
			Log::WriteToConsoleAndLog(m_cull->Text() + "\n");
			m_cull.reset();
			s_active  = false;
			s_current = nullptr;
		}
		return;
	}
	if (s_active) {
		EndPass();
		Finish();
	}
	std::error_code error;
	if (std::filesystem::remove("_cull", error)) [[unlikely]] {
		m_cull.emplace();
		s_active  = true;
		s_current = this;
		Log::WriteToConsoleAndLog("Culling test: runs for 540 frames, in which the scene should stand still\n");
		return;
	}
	if (!std::filesystem::remove("_probe", error)) [[likely]] {
		return;
	}
	if (!m_layout) {
		Create();
	}
	m_pictures      = std::filesystem::remove("_gbuffer", error);
	m_frame         = std::make_unique<Frame>();
	m_frame->number = next;
	m_step          = 0;
	m_draws         = 0;
	s_recorded      = 0;
	s_active        = true;
	s_current       = this;
	m_targets.clear();
	s_seen.clear();
	Log::WriteToConsoleAndLog(fmt::format("Pass probe: examining guest frame {}\n", next));
}

void PassProbe::Finish() {
	s_active        = false;
	s_current       = nullptr;
	auto& scheduler = m_context.GetCommandScheduler();
	auto& buffer    = scheduler.Current();
	auto& frame     = *m_frame;
	buffer.EndRendering();
	for (size_t i = 0; i < frame.records.size(); ++i) {
		frame.results.push_back(std::make_unique<Buffer>(m_context.GetGraphics(), scheduler,
		                                                 MemoryUsage::Download, 0,
		                                                 vk::BufferUsageFlagBits::eTransferDst,
		                                                 RecordChunkSize));
	}
	const auto command = Sync(buffer);
	for (size_t i = 0; i < frame.records.size(); ++i) {
		const vk::BufferCopy copy {0, 0, RecordChunkSize};
		command.copyBuffer(frame.records[i]->Handle(), frame.results[i]->Handle(), 1, &copy);
	}
	// Also for the data copied before.
	const vk::MemoryBarrier2 barrier {.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer,
	                                  .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
	                                  .dstStageMask  = vk::PipelineStageFlagBits2::eHost,
	                                  .dstAccessMask = vk::AccessFlagBits2::eHostRead};
	command.pipelineBarrier2(
	    vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
	Log::WriteToConsoleAndLog(fmt::format("Pass probe: guest frame {} is recorded, {} lines\n",
	                                      frame.number, frame.items.size()));
	// Keeps the buffers until the card is done with them.
	scheduler.DeferOperation([done = std::move(m_frame)] { Write(*done); });
}

void PassProbe::Write(const Frame& frame) {
	const auto name = fmt::format("_probe_{}.txt", frame.number);
	for (const auto* chunks: {&frame.results, &frame.data, &frame.pictures}) {
		for (const auto& chunk: *chunks) {
			chunk->Invalidate(0, chunk->Size());
		}
	}
	const auto read = [](const Frame::Chunks& chunks, uint32_t index, uint32_t per_chunk,
	                     uint64_t stride, void* to, size_t size) {
		std::memcpy(to, chunks[index / per_chunk]->Mapped().data() + index % per_chunk * stride, size);
	};
	std::string text = "line step what | in/out address format extent level layers | texels with NaN, with "
	                   "Inf, and by channel the finite values. A mean of inf is only a sum that is too large.\n";
	for (size_t i = 0; i < frame.items.size(); ++i) {
		const auto& item = frame.items[i];
		text += fmt::format("{:5} {}", i, item.text);
		if (item.kind == Frame::Kind::Image) {
			Record record {};
			read(frame.results, item.index, RecordsPerChunk, RecordStride, &record, sizeof(record));
			DescribeRecord(text, record, item.count);
		} else if (item.kind == Frame::Kind::Data) {
			std::vector<uint32_t> words(item.count / sizeof(uint32_t));
			read(frame.data, item.index, DataPerChunk, DataSize, words.data(),
			     words.size() * sizeof(uint32_t));
			DescribeData(text, words);
			if (item.whole != 0) {
				Record record {};
				read(frame.results, item.whole_index, RecordsPerChunk, RecordStride, &record, sizeof(record));
				DescribeCount(text, record, item.whole);
			}
		}
		text += '\n';
	}
	std::ofstream file(name, std::ios::binary);
	file << text;
	file.close();
	for (size_t i = 0; i < frame.pictures.size(); ++i) {
		const auto    pixels = frame.pictures[i]->Mapped();
		std::ofstream picture(frame.picture_names[i], std::ios::binary);
		picture.write(reinterpret_cast<const char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
	}
	Log::WriteToConsoleAndLog(file ? fmt::format("Pass probe: wrote {}\n", name)
	                               : fmt::format("Pass probe: cannot write {}\n", name));
}

void PassProbe::Note(std::string text) {
	if (m_cull) {
		return;
	}
	m_frame->items.push_back({.text = fmt::format("{:4} {} | {}", m_step, m_name, text)});
}

void PassProbe::Begin(std::string name) {
	if (m_cull) {
		return;
	}
	EndPass();
	m_step++;
	m_name = std::move(name);
}

void PassProbe::BeforeDraw(const HW::Context& hw) {
	if (m_cull) {
		return;
	}
	std::vector<std::byte> registers;
	const auto             add = [&](const auto& value) {
		const auto bytes = std::as_bytes(std::span {&value, 1});
		registers.insert(registers.end(), bytes.begin(), bytes.end());
	};
	for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; ++slot) {
		add(hw.GetRenderTarget(slot));
	}
	add(hw.GetColorControl().mode);
	if (registers != m_registers) {
		EndPass();
		m_registers = std::move(registers);
	}
}

void PassProbe::BeginDraw(std::string name, const DrawTargets& targets, bool alone) {
	if (m_cull) {
		return;
	}
	const auto& images = m_context.GetTextureCache().m_slot_images;
	const auto  colors = std::span {targets.colors, targets.color_count};
	const bool  same   = std::ranges::equal(
        m_targets, colors, [&](const Target& target, const RenderColorInfo& color) {
            return target.id == color.image_id && target.serial == images[color.image_id].serial &&
                   target.view == color.desc.view_info;
        });
	if (alone || !same) {
		EndPass();
	}
	if (m_draws == 0) {
		m_step++;
	}
	m_name = std::move(name);
}

void PassProbe::EndDraw(const DrawTargets& targets, std::span<PreparedBindings* const> stages,
                        bool alone) {
	if (m_cull) {
		const auto& extent = targets.depth.desc.info.extent;
		m_cull->CountDraw(targets.color_count == 0 && targets.depth.image_id && extent.width == extent.height);
		return;
	}
	const auto& images = m_context.GetTextureCache().m_slot_images;
	m_targets.clear();
	for (const auto& color: std::span {targets.colors, targets.color_count}) {
		m_targets.push_back({color.image_id, images[color.image_id].serial, color.desc.view_info});
	}
	m_depth = targets.depth.image_id;
	m_draws++;
	if (alone) {
		EndPass();
		Outputs(stages);
	}
}

void PassProbe::EndPass() {
	if (m_draws == 0) {
		return;
	}
	if (m_draws > 1) {
		m_name = fmt::format("pass of {} draws, last {}", m_draws, m_name);
	}
	m_draws             = 0;
	const auto targets  = std::exchange(m_targets, {});
	const bool pictures = m_pictures && targets.size() == 7;
	if (pictures) {
		Picture(m_depth, "depth");
	}
	for (const auto& target: targets) {
		const auto* image = m_context.GetTextureCache().m_slot_images.try_get(target.id);
		if (image == nullptr || image->serial != target.serial) {
			Note("out not examined: the image was replaced since");
			continue;
		}
		Examine(target.id, target.view, true);
		if (pictures) {
			Picture(target.id, std::to_string(&target - targets.data()));
		}
	}
}

void PassProbe::Picture(Common::SlotId id, const std::string& target) {
	auto* image = id ? m_context.GetTextureCache().m_slot_images.try_get(id) : nullptr;
	if (image == nullptr || !image->backing.image || image->backing.samples != 1 ||
	    !image->backing.subresource_states.empty() ||
	    image->backing.state.layout == vk::ImageLayout::eUndefined) {
		Note("no picture of target " + target);
		return;
	}
	const auto& backing = image->backing;
	const auto  before  = backing.state; // Put back: a draw being prepared may rely on it.
	const bool  depth   = image->info.IsDepth();
	const auto  size    = uint64_t {backing.extent.width} * backing.extent.height *
	                  (depth ? sizeof(float) : vk::blockSize(backing.format));
	auto&       scheduler = m_context.GetCommandScheduler();
	auto&       frame     = *m_frame;
	frame.pictures.push_back(std::make_unique<Buffer>(m_context.GetGraphics(), scheduler,
	                                                  MemoryUsage::Download, 0,
	                                                  vk::BufferUsageFlagBits::eTransferDst, size));
	frame.picture_names.push_back(fmt::format(
	    "_probe_{}_{}_{}_{:x}_{}_{}x{}.raw", frame.number, m_step, target, image->info.data.address,
	    vk::to_string(backing.format), backing.extent.width, backing.extent.height));
	const vk::BufferImageCopy copy {
	    .imageSubresource = {depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor, 0, 0, 1},
	    .imageExtent      = {backing.extent.width, backing.extent.height, 1}};
	image->Download({&copy, 1}, frame.pictures.back()->Handle(), 0, size);
	image->Transit(before.layout, before.access_mask, {}, scheduler.Current().Handle());
	s_recorded++;
}

void PassProbe::Inputs(std::span<PreparedBindings* const> stages) {
	if (m_cull) {
		return;
	}
	namespace IR = ShaderRecompiler::IR;
	for (const auto* stage: stages) {
		const auto& info = stage->runtime->module->info.info;
		if (info.uses_image_heap) {
			Note("in  not examined: images of the resident heap");
		}
		if (info.uses_dma) {
			AddressReads(*stage);
		}
		for (size_t i = 0; i < info.images.size(); ++i) {
			const auto& resource = info.images[i];
			if (resource.heap || (resource.resource_class != IR::ImageResourceClass::Sampled &&
			                      !resource.read && !resource.atomic)) {
				continue;
			}
			if (const auto& binding = stage->images[i]; binding.image_id) {
				Examine(binding.image_id, binding.desc.view_info, false);
			} else if (resource.indirect_root == IR::ImageResource::NoIndirectImage) {
				Note(fmt::format("in  image {} is bound as null", i));
			}
		}
	}
}

void PassProbe::AddressReads(const PreparedBindings& stage) {
	constexpr uint64_t Shown = MaxDwords * sizeof(uint32_t);
	const auto&        data  = stage.runtime->resources->user_data;
	if (data.size() < 2) {
		return;
	}
	const auto address = (uint64_t {data[1]} & 0xffffu) << 32u | (data[0] & ~3u);
	std::array<uint32_t, MaxDwords> memory {};
	if (address == 0 || !LibKernel::Memory::TryReadBacking(address, memory.data(), Shown)) {
		return;
	}
	auto text = fmt::format("in  by address 0x{:010x}, in system memory:", address);
	DescribeData(text, memory);
	Note(std::move(text));
	auto& buffers = m_context.GetBufferCache();
	if (const auto id = buffers.PeekBuffer(address, Shown)) {
		auto& buffer = buffers.GetBuffer(id);
		Data(fmt::format("in  by address 0x{:010x}, on the card", address), buffer.Handle(),
		     buffer.Offset(address), Shown);
	} else {
		Note(fmt::format("in  by address 0x{:010x}: no buffer on the card", address));
	}
}

void PassProbe::ReplaceAnswers(const PreparedBindings& stage) {
	// The same in 1.512 and 2.002. The first writes a bit for each of a cascade's 16 x 16 cells that the
	// camera can see, the second the last frame's depth as the new camera would see it, in units of the world.
	constexpr uint64_t SunGrid = 0xa33826183ba78631ull, CameraDepth = 0x04e3efa2626a3d83ull;
	constexpr float    Sky = 1e7f;
	const auto&        program = stage.runtime->module->info;
	const auto         shown   = m_cull->Current();
	auto&              buffer  = m_context.GetCommandScheduler().Current();
	if (program.shader_hash == SunGrid && shown != CullTest::AsCulled) {
		for (const auto& resource: program.info.buffers) {
			if ((!resource.written && !resource.atomic) || resource.descriptor_index == UINT32_MAX) {
				continue;
			}
			const auto& source = stage.buffer_sources[resource.descriptor_index];
			if (source.address == 0 || source.size == 0) {
				continue;
			}
			const auto& bound = stage.buffers[resource.descriptor_index]; // As in Outputs.
			buffer.EndRendering();
			Sync(buffer).fillBuffer(bound.buffer, bound.offset + bound.range - source.size, source.size,
			                        UINT32_MAX);
			(void)Sync(buffer);
		}
	} else if (program.shader_hash == CameraDepth && shown == CullTest::Everything) {
		for (size_t i = 0; i < program.info.images.size(); ++i) {
			const auto& binding = stage.images[i];
			if (!program.info.images[i].written || !binding.image_id) {
				continue;
			}
			auto&       image  = m_context.GetTextureCache().m_slot_images[binding.image_id];
			const auto& view   = binding.desc.view_info;
			const auto& states = image.backing.subresource_states;
			const auto  layout = states.empty() ? image.backing.state.layout
			                                    : states[view.base_level * image.info.resources.layers + view.base_layer].layout;
			if (layout != vk::ImageLayout::eGeneral || image.info.IsDepth()) {
				continue; // Not as the dispatch leaves it.
			}
			vk::ClearColorValue sky {};
			sky.float32[0] = Sky; // The image has one channel.
			const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, view.base_level, view.level_count,
			                                       view.base_layer, view.layer_count};
			buffer.EndRendering();
			Sync(buffer).clearColorImage(image.backing.image, layout, &sky, 1, &range);
			(void)Sync(buffer);
		}
	}
}

void PassProbe::Outputs(std::span<PreparedBindings* const> stages) {
	if (m_cull) {
		for (const auto* stage: stages) {
			ReplaceAnswers(*stage);
		}
		return;
	}
	for (const auto* stage: stages) {
		const auto& program = stage->runtime->module->info;
		if (program.has_address_writes) {
			Note("out not examined: stores by address");
		}
		if (program.info.uses_gds) {
			Note("out not examined: GDS");
		}
		for (size_t i = 0; i < program.info.images.size(); ++i) {
			const auto& resource = program.info.images[i];
			if (!resource.written && !resource.atomic) {
				continue;
			}
			if (const auto& binding = stage->images[i]; binding.image_id) {
				Examine(binding.image_id, binding.desc.view_info, true);
			} else {
				Note(fmt::format("out image {} is bound as null, or as a copy of a depth image", i));
			}
		}
		for (const auto& resource: program.info.buffers) {
			if ((!resource.written && !resource.atomic) || resource.descriptor_index == UINT32_MAX) {
				continue;
			}
			const auto& source = stage->buffer_sources[resource.descriptor_index];
			if (source.address == 0 || source.size == 0) {
				continue; // The stores are dropped.
			}
			// The binding begins before the guest's range where the alignment asks for it.
			const auto& bound = stage->buffers[resource.descriptor_index];
			Data(fmt::format("out buffer 0x{:010x} {} bytes", source.address, source.size), bound.buffer,
			     bound.offset + bound.range - source.size, source.size);
		}
	}
}

void PassProbe::Data(std::string text, vk::Buffer source, uint64_t offset, uint64_t size) {
	if (m_cull) {
		return;
	}
	auto& scheduler = m_context.GetCommandScheduler();
	auto& frame     = *m_frame;
	uint32_t whole = 0, whole_index = 0;
	if (size > DataSize) {
		whole       = static_cast<uint32_t>(std::min<uint64_t>(size / sizeof(uint32_t), UINT32_MAX));
		whole_index = Count(source, offset, size);
		size        = DataSize;
		text += ", the first 4096";
	}
	if (frame.data_count % DataPerChunk == 0) {
		frame.data.push_back(std::make_unique<Buffer>(
		    m_context.GetGraphics(), scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eTransferDst, DataSize * DataPerChunk));
	}
	const auto           index = frame.data_count++;
	const vk::BufferCopy copy {offset, index % DataPerChunk * DataSize, size};
	auto&                buffer = scheduler.Current();
	buffer.EndRendering();
	Sync(buffer).copyBuffer(source, frame.data.back()->Handle(), 1, &copy);
	(void)Sync(buffer);
	s_recorded++;
	Note(text + ":");
	auto& item = frame.items.back();
	item.kind  = Frame::Kind::Data;
	item.index = index;
	item.count = static_cast<uint32_t>(size);
	item.whole = whole;
	item.whole_index = whole_index;
}

uint32_t PassProbe::Count(vk::Buffer source, uint64_t offset, uint64_t size) {
	constexpr uint32_t GroupDwords = 256;
	const auto& limits  = m_context.GetGraphics().GetPhysicalDeviceProperties().limits;
	const auto  skipped = offset % std::max<uint64_t>(limits.minStorageBufferOffsetAlignment, 4);
	// More than the card lets one binding or dispatch have is left out.
	const auto range =
	    std::min({(skipped + size) & ~uint64_t {3}, uint64_t {limits.maxStorageBufferRange} & ~uint64_t {3},
	              uint64_t {limits.maxComputeWorkGroupCount[0]} * GroupDwords * sizeof(uint32_t)});
	auto& buffer = m_context.GetCommandScheduler().Current();
	buffer.EndRendering();
	const auto index   = NewRecord();
	const auto command = Sync(buffer);
	const vk::DescriptorBufferInfo record {m_frame->records.back()->Handle(),
	                                       index % RecordsPerChunk * RecordStride, sizeof(Record)};
	const vk::DescriptorBufferInfo words {source, offset - skipped, range};
	const auto                     skipped_dwords = static_cast<uint32_t>(skipped / sizeof(uint32_t));
	command.updateBuffer(record.buffer, record.offset + offsetof(Record, sums), sizeof(skipped_dwords),
	                     &skipped_dwords);
	(void)Sync(buffer);
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t i = 0; i < writes.size(); ++i) {
		writes[i].dstBinding      = i + 1;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType  = vk::DescriptorType::eStorageBuffer;
	}
	writes[0].pBufferInfo = &record;
	writes[1].pBufferInfo = &words;
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_data_pipeline);
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_layout, 0,
	                             static_cast<uint32_t>(writes.size()), writes.data());
	command.dispatch(static_cast<uint32_t>((range / sizeof(uint32_t) + GroupDwords - 1) / GroupDwords), 1, 1);
	(void)Sync(buffer);
	s_recorded++;
	return index;
}

uint32_t PassProbe::NewRecord() {
	auto& frame = *m_frame;
	if (frame.record_count % RecordsPerChunk == 0) {
		auto& scheduler = m_context.GetCommandScheduler();
		frame.records.push_back(std::make_unique<Buffer>(
		    m_context.GetGraphics(), scheduler, MemoryUsage::DeviceLocal, 0,
		    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc |
		        vk::BufferUsageFlagBits::eTransferDst,
		    RecordChunkSize));
		// The caller's barrier follows.
		Sync(scheduler.Current()).fillBuffer(frame.records.back()->Handle(), 0, RecordChunkSize, 0);
	}
	return frame.record_count++;
}

void PassProbe::Examine(Common::SlotId id, ImageViewInfo view, bool written) {
	if (m_cull) {
		return;
	}
	auto&      image  = m_context.GetTextureCache().m_slot_images[id];
	const auto way    = written ? "out" : "in ";
	const auto native = image.backing.image;
	const bool volume = image.backing.image_type == vk::ImageType::e3D;
	if (written) {
		NoteWrite(image.serial);
	}
	if (!HasFloatValues(view.format)) {
		view.format = image.backing.format; // A shader can store the bits of floats through an integer view.
	}
	if (volume) {
		view.base_layer  = 0; // All slices of the level.
		view.layer_count = 1;
	}
	const auto seen = [&](uint64_t level) {
		return Seen {image.serial, static_cast<uint64_t>(view.format), level, view.base_layer,
		             view.layer_count};
	};
	const auto place = fmt::format("{} 0x{:010x} {}", way, image.info.data.address,
	                               vk::to_string(view.format));
	const char* reason = nullptr;
	if (!native) {
		reason = "a stencil plane";
	} else if (image.info.IsDepth()) {
		reason = "depth";
	} else if (image.backing.samples != 1) {
		reason = "multisampled";
	} else if (!HasFloatValues(view.format)) {
		reason = "integers";
	} else if (!(image.backing.usage & vk::ImageUsageFlagBits::eSampled)) {
		reason = "it cannot be sampled";
	} else if (view.base_level + view.level_count > image.backing.mip_levels ||
	           view.base_layer + view.layer_count > image.backing.layers) {
		reason = "the view is larger than the image";
	}
	if (reason != nullptr) {
		if (s_seen.insert(seen(UINT64_MAX)).second) {
			Note(fmt::format("{} not examined: {}", place, reason));
		}
		return;
	}
	auto& scheduler = m_context.GetCommandScheduler();
	for (uint32_t level = view.base_level; level < view.base_level + view.level_count; ++level) {
		if (s_seen.contains(seen(level))) {
			continue;
		}
		const auto size = [level](uint32_t extent) { return std::max(extent >> level, 1u); };
		const auto width  = size(image.backing.extent.width);
		const auto height = size(image.backing.extent.height);
		const auto depth  = volume ? size(image.backing.extent.depth) : view.layer_count;
		const auto text   = fmt::format(
            "{} {}x{}x{} level {} layers {}-{}", place, width, height, volume ? depth : 1u, level,
            view.base_layer, view.base_layer + view.layer_count - 1u);

		// The state is put back as it was: a draw or dispatch being prepared may rely on it.
		const auto&                   states = image.backing.subresource_states;
		const bool                    whole  = states.empty();
		std::vector<VulkanImageState> before;
		for (uint32_t i = 0; i < (whole ? 1u : view.layer_count); ++i) {
			before.push_back(whole ? image.backing.state
			                       : states[level * image.info.resources.layers + view.base_layer + i]);
		}
		const bool unwritten = std::ranges::any_of(before, [](const VulkanImageState& state) {
			return state.layout == vk::ImageLayout::eUndefined;
		});
		if (unwritten || level < image.backing.first_level) {
			Note(fmt::format("{} not examined: {}", text,
			                 unwritten ? "nothing was ever written" : "the level has no memory"));
			s_seen.insert(seen(level));
			continue;
		}
		const bool readable = std::ranges::all_of(before, [](const VulkanImageState& state) {
			return state.layout == vk::ImageLayout::eShaderReadOnlyOptimal &&
			       state.access_mask == vk::AccessFlagBits2::eShaderRead;
		});
		using Range          = std::optional<ImageSubresourceRange>;
		const auto layers    = [&](uint32_t first, uint32_t count) {
			return whole ? Range {} : Range {ImageSubresourceRange {level, 1, first, count}};
		};

		auto single        = view;
		single.type        = volume ? vk::ImageViewType::e3D : vk::ImageViewType::e2DArray;
		single.aspect      = vk::ImageAspectFlagBits::eColor;
		single.base_level  = level;
		single.level_count = 1;
		single.min_lod     = 0;
		single.mapping     = {}; // As stored.
		single.usage       = vk::ImageUsageFlagBits::eSampled;
		const vk::DescriptorImageInfo source {nullptr, image.FindView(single),
		                                      vk::ImageLayout::eShaderReadOnlyOptimal};

		auto& buffer = scheduler.Current();
		buffer.EndRendering();
		const auto index   = NewRecord();
		const auto command = Sync(buffer);
		if (!readable) {
			image.Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderRead,
			              layers(view.base_layer, view.layer_count), command);
		}
		const vk::DescriptorBufferInfo record {m_frame->records.back()->Handle(),
		                                       index % RecordsPerChunk * RecordStride, sizeof(Record)};
		std::array<vk::WriteDescriptorSet, 2> writes {};
		for (uint32_t i = 0; i < writes.size(); ++i) {
			writes[i].dstBinding      = i;
			writes[i].descriptorCount = 1;
		}
		writes[0].descriptorType = vk::DescriptorType::eSampledImage;
		writes[0].pImageInfo     = &source;
		writes[1].descriptorType = vk::DescriptorType::eStorageBuffer;
		writes[1].pBufferInfo    = &record;
		command.bindPipeline(vk::PipelineBindPoint::eCompute, volume ? m_volume_pipeline : m_pipeline);
		command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_layout, 0,
		                             static_cast<uint32_t>(writes.size()), writes.data());
		command.dispatch((width + 7) / 8, (height + 7) / 8, depth);
		if (!readable) {
			for (uint32_t i = 0; i < before.size(); ++i) {
				image.Transit(before[i].layout, before[i].access_mask, layers(view.base_layer + i, 1),
				              command);
			}
		}
		(void)Sync(buffer);
		s_recorded++;
		s_seen.insert(seen(level)); // After the barriers, which count as writes.
		Note(text);
		auto& item = m_frame->items.back();
		item.kind  = Frame::Kind::Image;
		item.index = index;
		item.count = std::min<uint32_t>(vk::componentCount(view.format), 4u);
	}
}

} // namespace Libs::Graphics
