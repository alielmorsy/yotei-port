#include "graphics/host_gpu/renderer/earlyResults.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/particleCounts.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

constexpr auto ResultFlags = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst;

void Refuse(EarlyResults::Refusal why) noexcept {
	PerfDiag::GetStats().early_refused[static_cast<size_t>(why)].fetch_add(1, std::memory_order_relaxed);
}

} // namespace

EarlyResults::EarlyResults(RenderContext& context, bool checks)
    : m_context(context), m_checks(checks),
      m_results(context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::Download, 0, ResultFlags,
                Slots * MaxBytes),
      m_usual(context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::Download, 0, ResultFlags,
              checks ? Slots * MaxBytes : sizeof(uint32_t)),
      m_timeline(CreateTimeline(context.GetGraphics().device)) {
	auto&                           graphics = context.GetGraphics();
	const vk::CommandPoolCreateInfo pool {.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
	                                      .queueFamilyIndex = graphics.compute_queue_family};
	RequireVulkanSuccess(graphics.device.createCommandPool(&pool, nullptr, &m_pool), "create early command pool");
	const vk::CommandBufferAllocateInfo buffers {.commandPool        = m_pool,
	                                             .level              = vk::CommandBufferLevel::ePrimary,
	                                             .commandBufferCount = static_cast<uint32_t>(Slots)};
	RequireVulkanSuccess(graphics.device.allocateCommandBuffers(&buffers, m_commands.data()),
	                     "allocate early commands");
}

EarlyResults::~EarlyResults() {
	const auto& device = m_context.GetGraphics().device;
	const vk::SemaphoreWaitInfo wait {.semaphoreCount = 1, .pSemaphores = &m_timeline, .pValues = &m_started};
	RequireVulkanSuccess(device.waitSemaphores(&wait, UINT64_MAX), "wait for early dispatches");
	device.destroyCommandPool(m_pool, nullptr);
	device.destroySemaphore(m_timeline, nullptr);
}

bool EarlyResults::IsDone(uint64_t value) {
	if (m_done.load(std::memory_order_acquire) >= value) {
		return true;
	}
	uint64_t now = 0;
	RequireVulkanSuccess(m_context.GetGraphics().device.getSemaphoreCounterValue(m_timeline, &now),
	                     "look for finished early dispatches");
	auto known = m_done.load(std::memory_order_relaxed);
	while (known < now && !m_done.compare_exchange_weak(known, now, std::memory_order_acq_rel)) {
	}
	return now >= value;
}

void EarlyResults::WaitFor(uint64_t value) {
	if (IsDone(value)) {
		return;
	}
	// It takes a fraction of a millisecond, and Windows wakes a sleeping thread later than that.
	const auto start = std::chrono::steady_clock::now();
	while (!IsDone(value)) {
		if (std::chrono::steady_clock::now() - start > std::chrono::microseconds(300)) {
			const vk::SemaphoreWaitInfo wait {.semaphoreCount = 1, .pSemaphores = &m_timeline, .pValues = &value};
			RequireVulkanSuccess(m_context.GetGraphics().device.waitSemaphores(&wait, UINT64_MAX),
			                     "wait for an early dispatch");
			break;
		}
#if defined(__x86_64__) || defined(_M_X64)
		for (int i = 0; i < 32; ++i) _mm_pause();
#endif
	}
	PerfDiag::GetStats().early_wait_ns.fetch_add(
	    static_cast<uint64_t>(std::chrono::nanoseconds(std::chrono::steady_clock::now() - start).count()),
	    std::memory_order_relaxed);
}

uint64_t EarlyResults::Blocks(uint64_t vaddr, uint64_t size) noexcept {
	const auto first = vaddr >> 16u;
	const auto count = ((vaddr + size - 1u) >> 16u) - first + 1u;
	return count >= 64u ? UINT64_MAX : std::rotl((uint64_t {1} << count) - 1u, static_cast<int>(first % 64u));
}

bool EarlyResults::MayHold(uint64_t vaddr, uint64_t size) const noexcept {
	return size != 0 && vaddr < m_high.load(std::memory_order_acquire) &&
	       vaddr + size > m_low.load(std::memory_order_acquire) &&
	       (Blocks(vaddr, size) & m_blocks.load(std::memory_order_acquire)) != 0;
}

const EarlyResults::Range* EarlyResults::Find(uint64_t vaddr, uint64_t size, const Slot*& slot) const {
	const Range* found = nullptr;
	for (const auto& candidate: m_slots) {
		if (slot != nullptr && candidate.value < slot->value) continue;
		for (const auto& range: candidate.ranges) {
			if (range.address <= vaddr && vaddr + size <= range.address + range.size) {
				found = &range;
				slot  = &candidate;
			}
		}
	}
	return found;
}

bool EarlyResults::Load(uint64_t vaddr, void* data, uint64_t size) {
	if (!MayHold(vaddr, size) || ((vaddr | size) & 3u) != 0) [[likely]] {
		return false;
	}
	std::unique_lock lock(m_mutex);
	const Slot*      slot  = nullptr;
	const auto*      range = Find(vaddr, size, slot);
	if (range == nullptr) {
		return false;
	}
	const auto value  = slot->value;
	const auto offset = range->offset + (vaddr - range->address);
	const auto index  = static_cast<size_t>(slot - m_slots.data());
	lock.unlock();
	WaitFor(value);
	lock.lock();
	slot  = nullptr;
	range = Find(vaddr, size, slot);
	if (range == nullptr || slot->value != value) {
		return false; // Written again or stored to meanwhile.
	}
	m_results.Invalidate(offset, size);
	const auto words = std::span(reinterpret_cast<const uint32_t*>(m_results.Mapped().data() + offset), size / 4u);
	if (std::ranges::find(words, Untouched) != words.end()) {
		return false;
	}
	std::memcpy(data, words.data(), size);
	m_slots[index].loaded = true;
	PerfDiag::GetStats().early_loads.fetch_add(1, std::memory_order_relaxed);
	return true;
}

void EarlyResults::Forget(uint64_t vaddr, uint64_t size) {
	if (!MayHold(vaddr, size)) [[likely]] {
		return;
	}
	std::scoped_lock lock(m_mutex);
	for (auto& slot: m_slots) {
		// All of the range, as the processor's loads mostly take more than one part of it.
		std::erase_if(slot.ranges, [&](const auto& range) {
			return range.address < vaddr + size && vaddr < range.address + range.size;
		});
	}
}

void EarlyResults::NoteCheck(bool same, uint64_t later_ns) {
	auto& stats = PerfDiag::GetStats();
	stats.early_checked_loads.fetch_add(1, std::memory_order_relaxed);
	stats.early_later_ns.fetch_add(later_ns, std::memory_order_relaxed);
	if (!same) [[unlikely]] {
		stats.early_wrong_loads.fetch_add(1, std::memory_order_relaxed);
	}
}

void EarlyResults::NoteWait(uint64_t vaddr, uint64_t size) {
	const auto written = std::ranges::find_if(m_candidates, [&](const auto& candidate) {
		return candidate.address < vaddr + size && vaddr < candidate.address + candidate.size;
	});
	if (written == m_candidates.end()) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	const auto       known = std::ranges::find(m_shaders, written->shader, &Shader::hash);
	if (known != m_shaders.end()) {
		known->unread = 0;
	} else if (m_shaders.size() < MaxShaders) {
		m_shaders.push_back({written->shader});
		m_any.store(true, std::memory_order_relaxed);
	}
}

bool EarlyResults::CopyInput(const PreparedBindings::BufferSource& source, vk::DescriptorBufferInfo& info) {
	auto& buffers  = m_context.GetBufferCache();
	auto& textures = m_context.GetTextureCache();
	auto& stream   = buffers.GetUtilityBuffer(MemoryUsage::Stream);
	if (source.size == 0 || info.buffer == stream.Handle()) {
		return true; // Null, or a copy already.
	}
	// The card may have written an image there. The usual binding takes its texels, and guest memory may lack them.
	if (source.size > MaxInputBytes || buffers.HasGpuDirtyBytes(source.address, source.size) ||
	    textures.FindImageFromRange(source.address, source.size) ||
	    textures.WriteBackTick(source.address, source.size) != 0 ||
	    textures.ImageDownloadTick(source.address, source.size) != 0) {
		return false;
	}
	const auto [mapped, offset] = stream.Map(source.size, m_context.GetGraphics().StorageMinAlignment(), false);
	if (mapped == nullptr || !LibKernel::Memory::CopySparseMemory(source.address, mapped, source.size)) {
		return false;
	}
	stream.Commit();
	info = {stream.Handle(), offset, source.size};
	return true;
}

void EarlyResults::Run(CommandBuffer& buffer, const ShaderStageRuntime& stage, const PreparedBindings& usual,
                       const PipelineCache::Pipeline& pipeline, const uint32_t (&groups)[3]) {
	const auto& program   = stage.module->info;
	const auto& info      = program.info;
	auto&       scheduler = m_context.GetCommandScheduler();
	if (scheduler.GuestQueue() == 0 || info.uses_dma || info.uses_gds || program.has_address_writes ||
	    usual.shared_memory.buffer != nullptr ||
	    program.bindings.ray_query_dword != ShaderRecompiler::IR::PushData::NoStart ||
	    std::ranges::any_of(info.images, [](const auto& image) { return image.written || image.atomic; })) {
		return;
	}
	uint64_t bytes = 0;
	const auto alignment = std::max<uint64_t>(m_context.GetGraphics().StorageMinAlignment(), 4u);
	for (const auto& resource: info.buffers) {
		if ((resource.written || resource.atomic) && resource.descriptor_index != UINT32_MAX) {
			bytes += Common::AlignUp(usual.buffer_sources[resource.descriptor_index].size, alignment);
		}
	}
	if (bytes == 0 || bytes > MaxBytes) {
		return;
	}
	const auto writes = [&](auto&& each) {
		for (const auto& resource: info.buffers) {
			if (!resource.written && !resource.atomic) continue;
			if (resource.descriptor_index == UINT32_MAX) continue;
			const auto& source = usual.buffer_sources[resource.descriptor_index];
			if (source.address != 0 && source.size != 0) each(resource, source);
		}
	};
	writes([&](const auto&, const auto& source) {
		// The newest writer of a place counts, so an older one there goes.
		for (auto& candidate: m_candidates) {
			if (candidate.address == source.address) candidate = {};
		}
		m_candidates[m_next_candidate++ % m_candidates.size()] = {source.address, source.size, program.shader_hash};
	});
	if (!m_any.load(std::memory_order_relaxed)) {
		return;
	}
	const auto value = m_started + 1u;
	auto&      slot  = m_slots[value % Slots];
	{
		std::scoped_lock lock(m_mutex);
		const auto       known = std::ranges::find(m_shaders, program.shader_hash, &Shader::hash);
		if (known == m_shaders.end()) {
			return;
		}
		if ((value > Slots && !IsDone(value - Slots)) || slot.compares) [[unlikely]] {
			Refuse(Refusal::Slot);
			return;
		}
		if (slot.value != 0) {
			const auto last = std::ranges::find(m_shaders, slot.shader, &Shader::hash);
			if (last != m_shaders.end()) {
				last->unread = slot.loaded ? 0u : last->unread + 1u;
			}
		}
		slot.ranges.clear();
		slot.value  = 0;
		slot.loaded = false;
		if (known->unread > MaxUnread) [[unlikely]] {
			m_shaders.erase(known);
			m_any.store(!m_shaders.empty(), std::memory_order_relaxed);
			return;
		}
	}
	// Bytes and half words too: the rest of their word would keep the pattern, and Load could not tell.
	if (info.buffer_u8 || info.buffer_u16 || std::ranges::any_of(info.buffers, [](const auto& resource) {
		    return resource.atomic || (resource.written && resource.read);
	    })) {
		Refuse(Refusal::Output);
		return;
	}
	if (pipeline.Ready() == nullptr) [[unlikely]] {
		Refuse(Refusal::Pipeline);
		return;
	}
	auto& textures = m_context.GetTextureCache();
	for (uint32_t i = 0; i < info.images.size(); ++i) {
		if (info.images[i].heap || !usual.images[i].image_id) continue;
		if (const auto& image = textures.GetImage(usual.images[i].image_id); !image.IsSettled()) {
			// The first few, and now and then one: the reason can change once the game goes on.
			if (static uint32_t refused = 0; m_checks && (refused++ < 16 || refused % 211 == 0)) [[unlikely]] {
				std::fprintf(stderr, "EARLY_RESULTS unsettled: shader %016llx image %u at 0x%llx %ux%u format %s size %llu:%s\n",
				             static_cast<unsigned long long>(program.shader_hash), i,
				             static_cast<unsigned long long>(image.info.data.address), image.info.extent.width,
				             image.info.extent.height, vk::to_string(image.info.pixel_format).c_str(),
				             static_cast<unsigned long long>(image.info.data.size), image.WhyUnsettled().c_str());
			}
			Refuse(Refusal::Image);
			return;
		}
	}
	if (pipeline.uses_image_heap && !m_context.GetImageHeap().IsSettled()) {
		Refuse(Refusal::Heap);
		return;
	}
	// Words that the card itself copies into the shader's tables, in the submission this one goes ahead of.
	const auto& user   = stage.resources->user_data;
	auto* const counts = ParticleCounts::g_table.load(std::memory_order_relaxed);
	if (!stage.resources->gpu_srt_words.empty() ||
	    (counts != nullptr && user.size() >= 2 &&
	     counts->Find(uint64_t {user[1]} << 32u | user[0]) != nullptr)) {
		Refuse(Refusal::Buffer);
		return;
	}

	m_bindings         = usual;
	const auto& layout = program.bindings;
	const auto  bind   = [&](uint32_t index, uint64_t size) { // At the start of its descriptor.
		m_bindings.shader_data[layout.memory_offset_dword + index / 4u] &= ~(0xffu << ((index % 4u) * 8u));
		m_bindings.shader_data[layout.MemorySizeDword() + index] = static_cast<uint32_t>(size);
	};
	std::vector<Range> ranges;
	auto               offset = (value % Slots) * MaxBytes;
	const auto         begin  = offset;
	for (const auto& resource: info.buffers) {
		const auto index = resource.descriptor_index;
		if (index == UINT32_MAX) continue;
		const auto& source = usual.buffer_sources[index];
		auto&       bound  = m_bindings.buffers[index];
		if (resource.written) {
			if (source.address == 0 || source.size == 0) continue;
			ranges.push_back({source.address, source.size, offset});
			bound   = {m_results.Handle(), offset, source.size};
			offset += Common::AlignUp(source.size, alignment);
		} else {
			const auto before = bound;
			if (!CopyInput(source, bound)) {
				Refuse(Refusal::Buffer);
				return;
			}
			if (bound == before) continue; // With its offset within the descriptor.
		}
		bind(index, source.size);
	}
	if (layout.descriptor_counts[static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::ShaderData)] != 0) {
		auto&      stream = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		const auto size   = m_bindings.shader_data.size() * sizeof(uint32_t);
		m_bindings.shader_data_buffer = {
		    stream.Handle(), stream.Copy(m_bindings.shader_data.data(), size, 256), size};
	}
	std::ranges::fill(std::span(reinterpret_cast<uint32_t*>(m_results.Mapped().data() + begin), (offset - begin) / 4u),
	                  Untouched);
	m_results.Flush(begin, offset - begin);

	auto&      graphics = m_context.GetGraphics();
	const auto command  = m_commands[value % Slots];
	const vk::CommandBufferBeginInfo once {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	RequireVulkanSuccess(command.begin(&once), "begin early commands");
	if (layout.UsesPushData()) {
		ShaderRecompiler::IR::PushData push;
		std::ranges::copy(m_bindings.shader_data, push.dwords.begin() + layout.push_data_start_dword);
		command.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0, sizeof(push), push.dwords.data());
	}
	if (pipeline.uses_image_heap) {
		m_context.GetImageHeap().Bind(command, pipeline.pipeline_layout);
	}
	if (!pipeline.set_writes.empty()) {
		// The tick of the usual dispatch, which the set is free after, waits for this one.
		const auto set = pipeline.uses_push_descriptors
		                     ? vk::DescriptorSet {}
		                     : m_context.GetDescriptorHeap().Commit(pipeline.descriptor_set_layout);
		PreparedBindings*                       bindings = &m_bindings;
		std::array<vk::DescriptorBufferInfo, 2> address_buffers;
		const auto& descriptors =
		    m_context.GetRenderExecutor().DescribeWrites(std::span {&bindings, 1u}, set, address_buffers);
		const auto count = static_cast<uint32_t>(descriptors.size());
		if (pipeline.uses_push_descriptors) {
			command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, pipeline.pipeline_layout, 0, count,
			                             descriptors.data());
		} else {
			graphics.device.updateDescriptorSets(count, descriptors.data(), 0, nullptr);
			command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipeline.pipeline_layout, 0, 1, &set, 0,
			                           nullptr);
		}
	}
	command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.Ready());
	command.dispatch(groups[0], groups[1], groups[2]);
	const vk::MemoryBarrier2 read {.srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
	                               .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
	                               .dstStageMask  = vk::PipelineStageFlagBits2::eHost,
	                               .dstAccessMask = vk::AccessFlagBits2::eHostRead};
	command.pipelineBarrier2(vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &read});
	RequireVulkanSuccess(command.end(), "end early commands");

	const vk::CommandBufferSubmitInfo commands {.commandBuffer = command};
	const vk::SemaphoreSubmitInfo     signal {
	        .semaphore = m_timeline, .value = value, .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
	// Done already, as IsSettled asked for no later tick. The wait makes what that work wrote visible to this queue.
	const auto&                   master = scheduler.GetMasterSemaphore();
	const vk::SemaphoreSubmitInfo written {.semaphore = master.Handle(),
	                                       .value     = master.KnownGraphicsTick(),
	                                       .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
	const vk::SubmitInfo2 submit {.waitSemaphoreInfoCount   = 1,
	                              .pWaitSemaphoreInfos      = &written,
	                              .commandBufferInfoCount   = 1,
	                              .pCommandBufferInfos      = &commands,
	                              .signalSemaphoreInfoCount = 1,
	                              .pSignalSemaphoreInfos    = &signal};
	{
		Common::LockGuard lock(graphics.early_queue_mutex);
		RequireVulkanSuccess(graphics.early_queue.submit2(1, &submit, nullptr), "submit an early dispatch");
	}
	m_started = value;
	// The guest can know the result from here on, as after a label, and store new inputs. The usual dispatch must not
	// see them, whether by an upload that goes ahead of it or by one that another thread still copies.
	scheduler.NoteGuestSignal();
	{
		std::scoped_lock lock(m_mutex);
		slot.value  = value;
		slot.shader = program.shader_hash;
		slot.ranges = std::move(ranges);
		uint64_t low = UINT64_MAX, high = 0, blocks = 0;
		for (const auto& live: m_slots) {
			for (const auto& range: live.ranges) {
				low  = std::min(low, range.address);
				high = std::max(high, range.address + range.size);
				blocks |= Blocks(range.address, range.size);
			}
		}
		// Each of them covers what stays, also beside an old one of the others.
		m_low.store(low, std::memory_order_release);
		m_high.store(high, std::memory_order_release);
		m_blocks.store(blocks, std::memory_order_release);
	}
	PerfDiag::GetStats().early_made.fetch_add(1, std::memory_order_relaxed);
	if (m_checks) [[unlikely]] {
		Compare(buffer, slot, usual, program);
	}
}

void EarlyResults::Compare(CommandBuffer& buffer, Slot& slot, const PreparedBindings& usual,
                           const ShaderRecompiler::IR::CompiledShaderInfo& program) {
	// Behind the usual dispatch.
	const auto command = buffer.Handle();
	auto       offset  = (slot.value % Slots) * MaxBytes;
	const auto alignment = std::max<uint64_t>(m_context.GetGraphics().StorageMinAlignment(), 4u);
	std::vector<Range> ranges;
	for (const auto& resource: program.info.buffers) {
		if (!resource.written || resource.descriptor_index == UINT32_MAX) continue;
		const auto& source = usual.buffer_sources[resource.descriptor_index];
		if (source.address == 0 || source.size == 0) continue;
		const auto&          from = usual.buffers[resource.descriptor_index];
		const vk::BufferCopy copy {from.offset + (from.range - source.size), offset, source.size};
		command.copyBuffer(from.buffer, m_usual.Handle(), 1, &copy);
		ranges.push_back({source.address, source.size, offset});
		offset += Common::AlignUp(source.size, alignment);
	}
	const vk::MemoryBarrier2 read {.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer,
	                               .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
	                               .dstStageMask  = vk::PipelineStageFlagBits2::eHost,
	                               .dstAccessMask = vk::AccessFlagBits2::eHostRead};
	command.pipelineBarrier2(vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &read});
	slot.compares = true;
	m_context.GetCommandScheduler().DeferOperation(
	    [this, &slot, ranges = std::move(ranges), shader = program.shader_hash] {
		    auto& stats = PerfDiag::GetStats();
		    for (const auto& range: ranges) {
			    m_results.Invalidate(range.offset, range.size);
			    m_usual.Invalidate(range.offset, range.size);
			    const auto* early  = m_results.Mapped().data() + range.offset;
			    const auto* late   = m_usual.Mapped().data() + range.offset;
			    uint64_t    wrong  = 0, first = 0, untouched = 0;
			    for (uint64_t at = 0; at + 4u <= range.size; at += 4u) {
				    uint32_t a = 0, b = 0;
				    std::memcpy(&a, early + at, 4u);
				    std::memcpy(&b, late + at, 4u);
				    if (a == Untouched) {
					    untouched++;
				    } else if (a != b) {
					    first = wrong++ == 0 ? at : first;
				    }
			    }
			    // One that wrote nothing gives the guest nothing, so it does not count as right.
			    const bool missed = untouched == range.size / 4u;
			    stats.early_compared.fetch_add(1, std::memory_order_relaxed);
			    stats.early_words.fetch_add(range.size / 4u, std::memory_order_relaxed);
			    stats.early_untouched.fetch_add(untouched, std::memory_order_relaxed);
			    if (missed && stats.early_missed.fetch_add(1, std::memory_order_relaxed) < 20) [[unlikely]] {
				    std::fprintf(stderr, "EARLY_RESULTS missed: shader %016llx at 0x%llx size %llu wrote nothing\n",
				                 static_cast<unsigned long long>(shader),
				                 static_cast<unsigned long long>(range.address),
				                 static_cast<unsigned long long>(range.size));
			    }
			    if (wrong != 0 && stats.early_wrong.fetch_add(1, std::memory_order_relaxed) < 20) [[unlikely]] {
				    uint32_t a = 0, b = 0;
				    std::memcpy(&a, early + first, 4u);
				    std::memcpy(&b, late + first, 4u);
				    std::fprintf(stderr,
				                 "EARLY_RESULTS wrong: shader %016llx at 0x%llx size %llu, %llu words differ, the first at "
				                 "+0x%llx: %08x early, %08x in its place\n",
				                 static_cast<unsigned long long>(shader),
				                 static_cast<unsigned long long>(range.address),
				                 static_cast<unsigned long long>(range.size), static_cast<unsigned long long>(wrong),
				                 static_cast<unsigned long long>(first), a, b);
			    }
		    }
		    slot.compares = false;
	    });
}

} // namespace Libs::Graphics
