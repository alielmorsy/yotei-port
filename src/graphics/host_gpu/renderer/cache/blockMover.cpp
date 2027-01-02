#include "graphics/host_gpu/renderer/cache/blockMover.h"

#include "common/config.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/passProbe.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
#include "graphics/gpu_v2/adapter/gpuV2Allocator.h"

#include <algorithm>
#include <cstring>
#include <fmt/format.h>
#include <functional>
#include <string_view>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {

using Kyty::GpuV2::BlockUser;

namespace {

constexpr uint64_t MiB = 1024 * 1024;

// Of one frame, when it looks for a block or moves something. What is under way ends first.
constexpr auto MostTime = std::chrono::microseconds(200);

[[nodiscard]] bool IsLarge(const Kyty::GpuV2::LooseBlock& block) noexcept {
	return block.used + block.holes >= GraphicContext::MemoryBlockSize;
}

struct Owner {
	BlockUser      kind;
	Common::SlotId id;
};

[[nodiscard]] Owner OwnerOf(uint64_t owner) noexcept {
	return {static_cast<BlockUser>(owner >> 32u), Common::SlotId {static_cast<uint32_t>(owner)}};
}

// Copies of all levels, layers and aspects to a buffer, one after the other, and their bytes. None for a kind whose
// bytes a buffer cannot show: samples, and depths of 24 bits, whose fourth byte is undefined.
[[nodiscard]] std::pair<std::vector<vk::BufferImageCopy>, uint64_t> CopiesOut(const VulkanImage& image) {
	std::vector<vk::BufferImageCopy> copies;
	uint64_t                         bytes = 0;
	if (image.samples != 1 || image.format == vk::Format::eD24UnormS8Uint ||
	    image.format == vk::Format::eX8D24UnormPack32) {
		return {};
	}
	const auto aspects = ImageAspectMask(image.format);
	for (const auto aspect: {vk::ImageAspectFlagBits::eColor, vk::ImageAspectFlagBits::eDepth,
	                         vk::ImageAspectFlagBits::eStencil}) {
		if (!(aspects & aspect)) {
			continue;
		}
		const uint64_t texel = aspect == vk::ImageAspectFlagBits::eColor     ? vk::blockSize(image.format)
		                       : aspect == vk::ImageAspectFlagBits::eStencil ? 1u
		                                                                     : DepthStencilTransferBytes(image.format);
		for (uint32_t level = 0; level < image.mip_levels; ++level) {
			const vk::Extent3D extent {std::max(image.extent.width >> level, 1u),
			                           std::max(image.extent.height >> level, 1u),
			                           std::max(image.extent.depth >> level, 1u)};
			bytes = (bytes + texel * 4u - 1u) / (texel * 4u) * (texel * 4u);
			copies.push_back({.bufferOffset     = bytes,
			                  .imageSubresource = {aspect, level, 0, image.layers},
			                  .imageExtent      = extent});
			bytes += texel * extent.width * extent.height * extent.depth * image.layers;
		}
	}
	return {std::move(copies), bytes};
}

} // namespace

BlockStay BlockMover::Look(uint64_t owner, VkDeviceMemory block) {
	const auto [kind, id] = OwnerOf(owner);
	if (kind == BlockUser::Buffer) {
		const auto* buffer = m_context.GetBufferCache().TryGetBuffer(id);
		if (buffer == nullptr || buffer->is_deleted || buffer->Memory() != block) {
			return BlockStay::Leaving;
		}
		return BlockStay::Moves;
	}
	return kind == BlockUser::Image ? m_context.GetTextureCache().WhyStays(id, block) : BlockStay::Unknown;
}

BlockMover::Needs BlockMover::NeedsOf(uint64_t owner) {
	const auto [kind, id] = OwnerOf(owner);
	if (kind == BlockUser::Buffer) {
		return {m_context.GetBufferCache().GetBuffer(id).Size(), 256};
	}
	const auto needs = m_context.GetGraphics().device.getImageMemoryRequirements(
	    m_context.GetTextureCache().GetUntouched(id).backing.image);
	return {needs.size, needs.alignment};
}

void BlockMover::Stop() {
	if (m_block != VK_NULL_HANDLE) {
		m_block    = VK_NULL_HANDLE;
		m_block_id = 0;
		m_to_move.clear();
		Kyty::GpuV2::DrainBlock(m_context.GetGraphics().allocator, VK_NULL_HANDLE);
	}
}

void BlockMover::GiveUp(uint64_t& reason) {
	reason++;
	m_given_up.push_back(m_block_id);
	Stop();
}

// The block with the most holes for the bytes to copy. Only one whose users can all move, and only if the holes of the
// other loose ones of the same size could take them twice over: what lies between others seldom fits exactly.
// 64 MiB blocks always go before smaller ones; smaller ones are only compacted once their loose holes reach 128 MiB.
bool BlockMover::Choose() {
	const auto allocator   = m_context.GetGraphics().allocator;
	auto       blocks      = Kyty::GpuV2::ListLooseBlocks(allocator);
	// Drop stale entries so m_given_up stays bounded and blocks that left the loose list can be retried.
	std::erase_if(m_given_up, [&](uint64_t id) {
		return std::ranges::none_of(blocks, [&](const auto& block) { return block.id == id; });
	});
	uint64_t   holes_large = 0;
	uint64_t   holes_small = 0;
	for (const auto& block: blocks) {
		(IsLarge(block) ? holes_large : holes_small) += block.holes;
	}
	std::ranges::sort(blocks, std::greater {}, [](const auto& block) {
		return static_cast<double>(block.holes) / static_cast<double>(block.used);
	});
	// Always empty 64 MiB blocks first: four times as much room per driver free.
	std::ranges::stable_partition(blocks, IsLarge);
	const bool compact_small = holes_small >= 128 * MiB;
	const auto start         = std::chrono::steady_clock::now();
	const auto best          = std::ranges::find_if(blocks, [&](const auto& block) {
		const bool     large = IsLarge(block);
		const uint64_t holes = large ? holes_large : holes_small;
		return (large || compact_small) && std::chrono::steady_clock::now() - start < MostTime &&
		       std::ranges::find(m_given_up, block.id) == m_given_up.end() &&
		       holes >= block.holes + block.used * 2 && std::ranges::all_of(block.users, [&](uint64_t owner) {
			       return Look(owner, block.memory) == BlockStay::Moves;
		       });
	});
	if (best != blocks.end()) {
		m_block    = best->memory;
		m_block_id = best->id;
		m_to_move  = std::move(best->users);
		Kyty::GpuV2::DrainBlock(allocator, m_block);
		return true;
	}
	m_given_up.clear();
	return false;
}

void BlockMover::Run() {
	const auto mode = Config::GetGpuBackendConfig().move_blocks;
	if (mode == 0) [[likely]] {
		return;
	}
	// An area that loads asks for hundreds of MB within seconds, so start compacting before the card spills.
	constexpr int64_t Ahead     = 512 * MiB;
	const auto&       graphics  = m_context.GetGraphics();
	const int64_t     card_room = graphics.CardRoom();
	const bool        want_work = graphics.IsCardFull() || graphics.IsOverBudget(Ahead) || card_room < Ahead;
	if (!want_work || PassProbe::s_active || !m_context.GetCommandScheduler().Active()) {
		Stop();
		return;
	}
	if (graphics.IsCardFull() || card_room < 0) {
		// While spilling, keep a partially drained block across brief upload bursts and resume sooner.
		if (!m_context.GetBufferCache().IsQuiet(15)) {
			return;
		}
	} else if (!m_context.GetBufferCache().IsQuiet()) {
		Stop();
		return;
	}
	Step(mode == 2);
}

void BlockMover::Step(bool check) {
	// Windows takes about 15 ms for a block that goes back, so normally not more than six a minute. Once the card
	// is spilling, each frame loses more than that to what lies in system memory.
	constexpr int64_t  FarOver   = 512 * MiB;
	constexpr uint64_t MostBytes = 8 * MiB; // Except for a single larger one.
	auto&              graphics  = m_context.GetGraphics();
	const auto         start     = std::chrono::steady_clock::now();
	const int64_t      card_room = graphics.CardRoom();
	const bool         far_over  = graphics.IsOverBudget(-FarOver) || card_room < 0;
	const bool         heavy     = card_room < -static_cast<int64_t>(256 * MiB);
	const auto         most_time = far_over ? MostTime * 5 : MostTime;
	if (m_block == VK_NULL_HANDLE) {
		if (start >= m_next_choice) [[unlikely]] {
			const bool chosen = Choose(); // Which is this frame's share.
			// When nothing is left to try, wait the normal 10 s before starting a new round over given-up blocks.
			m_next_choice = start + std::chrono::seconds(chosen ? (heavy ? 1 : far_over ? 2 : 10) : 10);
		}
		return;
	}
	if (graphics.IsFreeing()) {
		return; // New memory would wait for that.
	}
	uint64_t bytes = 0;
	while (!m_to_move.empty() && std::chrono::steady_clock::now() - start < most_time) {
		const auto owner = m_to_move.back();
		const auto stay  = Look(owner, m_block);
		if (stay == BlockStay::Leaving) { // It went, or got other memory by itself.
			m_to_move.pop_back();
			continue;
		}
		if (stay != BlockStay::Moves) {
			GiveUp(m_came_to_stay);
			return;
		}
		const auto user = NeedsOf(owner);
		if (bytes != 0 && bytes + user.size > MostBytes) {
			return;
		}
		if (!Kyty::GpuV2::HasRoomInBlocks(graphics.allocator, user.size, user.alignment)) {
			GiveUp(m_no_room);
			return;
		}
		const auto now_in = Move(owner, check);
		if (now_in == VK_NULL_HANDLE) {
			GiveUp(m_failed);
			return;
		}
		m_to_move.pop_back();
		bytes += user.size;
		m_bytes += user.size;
		if (now_in == m_block) [[unlikely]] {
			GiveUp(m_no_room); // Another thread took the room meanwhile.
			return;
		}
	}
	if (m_to_move.empty()) {
		m_emptied++;
		Stop();
	}
}

VkDeviceMemory BlockMover::Move(uint64_t owner, bool check) {
	const auto [kind, id] = OwnerOf(owner);
	if (kind == BlockUser::Buffer) {
		auto&       buffers = m_context.GetBufferCache();
		const auto  remade  = buffers.RemakeBuffer(id);
		if (check) {
			// The old one stays until the card is done with this submission.
			Compare(buffers.GetBuffer(id), buffers.GetBuffer(remade));
			Spoil(buffers.GetBuffer(id));
		}
		m_buffers++;
		return buffers.GetBuffer(remade).Memory();
	}
	auto& scheduler = m_context.GetCommandScheduler();
	auto& textures  = m_context.GetTextureCache();
	// Before the lock of the textures: it may submit.
	scheduler.WaitForCompute(PerfDiag::AsyncWait::Copy);
	auto moved = textures.MoveImage(id);
	if (!moved) {
		return VK_NULL_HANDLE;
	}
	if (check) {
		Compare(moved->before, textures.GetUntouched(id));
		Spoil(moved->before);
	}
	scheduler.DeferOperation([&graphics = m_context.GetGraphics(), old = std::move(*moved)]() mutable {
		if (!old.views.empty()) {
			graphics.DeleteViews(std::move(old.views));
		}
		graphics.DeleteImage(old.before);
	});
	m_images++;
	VmaAllocationInfo info {};
	vmaGetAllocationInfo(m_context.GetGraphics().allocator, textures.GetUntouched(id).backing.allocation, &info);
	return info.deviceMemory;
}

// With zeros, not with something louder: whatever reads it draws nothing or black, while wrong counts, indices and
// addresses could lose the device.
void BlockMover::Spoil(Buffer& before) {
	if (m_context.GetBufferCache().IsBeingRead(before)) {
		m_checks->left++; // Its readback runs on another queue, which this would not wait for.
		return;
	}
	before.Fill(0, before.Size(), 0);
	m_checks->spoiled++;
}

void BlockMover::Spoil(const VulkanImage& before) {
	if (!before.subresource_states.empty() || before.state.layout != vk::ImageLayout::eTransferSrcOptimal) {
		m_checks->left++; // Nothing was ever in it.
		return;
	}
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	const auto                      command = scheduler.Current().Handle();
	const vk::ImageSubresourceRange all {ImageAspectMask(before.format), 0, VK_REMAINING_MIP_LEVELS, 0,
	                                     VK_REMAINING_ARRAY_LAYERS};
	const auto barrier = [&](vk::ImageLayout from, vk::AccessFlags2 written, vk::AccessFlags2 next) {
		vk::ImageMemoryBarrier2 change {};
		change.srcStageMask        = vk::PipelineStageFlagBits2::eAllCommands;
		change.srcAccessMask       = written;
		change.dstStageMask        = vk::PipelineStageFlagBits2::eAllCommands;
		change.dstAccessMask       = next;
		change.oldLayout           = from;
		change.newLayout           = vk::ImageLayout::eGeneral;
		change.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		change.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		change.image               = before.image;
		change.subresourceRange    = all;
		vk::DependencyInfo dependency {};
		dependency.imageMemoryBarrierCount = 1;
		dependency.pImageMemoryBarriers    = &change;
		command.pipelineBarrier2(dependency);
	};
	barrier(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eMemoryWrite, vk::AccessFlagBits2::eTransferWrite);
	if (all.aspectMask == vk::ImageAspectFlagBits::eColor) {
		vk::ClearColorValue loud {}; // Magenta, and small numbers where a shader may count with them.
		if (std::string_view(vk::componentNumericFormat(before.format, 0)).ends_with("INT")) {
			loud.uint32[0] = loud.uint32[1] = loud.uint32[2] = loud.uint32[3] = 1;
		} else {
			loud.float32[0] = loud.float32[2] = loud.float32[3] = 1.0f;
		}
		command.clearColorImage(before.image, vk::ImageLayout::eGeneral, &loud, 1, &all);
	} else {
		const vk::ClearDepthStencilValue loud {0.5f, 0xaau};
		command.clearDepthStencilImage(before.image, vk::ImageLayout::eGeneral, &loud, 1, &all);
	}
	barrier(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eTransferWrite,
	        vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);
	m_checks->spoiled++;
}

void BlockMover::Compare(const Buffer& before, const Buffer& after) {
	auto&      scheduler = m_context.GetCommandScheduler();
	const auto size      = after.Size();
	auto       both      = std::make_unique<Buffer>(m_context.GetGraphics(), scheduler, MemoryUsage::Download, 0,
	                                                vk::BufferUsageFlagBits::eTransferDst, size * 2);
	both->CopyFrom(scheduler.Current(), before, 0, 0, size);
	both->CopyFrom(scheduler.Current(), after, 0, size, size);
	CompareLater(std::move(both), size, after.CpuAddress());
}

void BlockMover::Compare(const VulkanImage& before, Image& after) {
	const auto [copies, size] = CopiesOut(before);
	// MoveTo leaves it in this layout, unless there was nothing in it.
	if (copies.empty() || size > 64 * MiB || !before.subresource_states.empty() ||
	    before.state.layout != vk::ImageLayout::eTransferSrcOptimal) {
		m_checks->skipped++;
		return;
	}
	auto& scheduler = m_context.GetCommandScheduler();
	auto  both      = std::make_unique<Buffer>(m_context.GetGraphics(), scheduler, MemoryUsage::Download, 0,
	                                           vk::BufferUsageFlagBits::eTransferDst, size * 2);
	scheduler.EndRendering();
	after.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead, {},
	              scheduler.Current().Handle());
	auto second = copies;
	for (auto& copy: second) {
		copy.bufferOffset += size;
	}
	const auto command = scheduler.Current().Handle();
	command.copyImageToBuffer(before.image, vk::ImageLayout::eTransferSrcOptimal, both->Handle(),
	                          static_cast<uint32_t>(copies.size()), copies.data());
	command.copyImageToBuffer(after.backing.image, vk::ImageLayout::eTransferSrcOptimal, both->Handle(),
	                          static_cast<uint32_t>(second.size()), second.data());
	CompareLater(std::move(both), size, after.info.data.address);
}

void BlockMover::CompareLater(std::unique_ptr<Buffer> both, uint64_t size, uint64_t address) {
	auto&                   scheduler = m_context.GetCommandScheduler();
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	barrier.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = both->Handle();
	barrier.size                = VK_WHOLE_SIZE;
	scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                                             vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1, &barrier, 0,
	                                             nullptr);
	scheduler.DeferOperation([both = std::move(both), size, address, checks = m_checks] {
		both->Invalidate(0, size * 2);
		const auto* bytes = both->Mapped().data();
		checks->compared++;
		if (std::memcmp(bytes, bytes + size, size) != 0) {
			checks->wrong++;
			Log::WriteToConsoleAndLog(fmt::format("BLOCK_MOVES: wrong contents after a move, 0x{:x}+0x{:x}\n", address,
			                                      size));
		}
	});
}

void BlockMover::DumpDiagStats(FILE* out) {
	constexpr std::array<const char*, static_cast<size_t>(BlockStay::Count)> Names {
	    "", "of the emulator's own", "leaving", "shown", "known to an upscaler", "block textures", "bound"};
	std::array<uint32_t, Names.size()> stays {};
	uint32_t                           movable = 0, buffers_only = 0;
	uint64_t                           holes   = 0;
	const auto blocks = Kyty::GpuV2::ListLooseBlocks(m_context.GetGraphics().allocator);
	uint64_t   holes_small = 0;
	for (const auto& block: blocks) {
		holes_small += IsLarge(block) ? 0 : block.holes;
	}
	const bool compact_small = holes_small >= 128 * MiB;
	for (const auto& block: blocks) {
		bool moves = IsLarge(block) || compact_small, buffers = true;
		for (const auto owner: block.users) {
			const auto stay = Look(owner, block.memory);
			moves &= stay == BlockStay::Moves;
			buffers &= OwnerOf(owner).kind == BlockUser::Buffer;
			stays[static_cast<size_t>(stay)]++;
		}
		movable += moves ? 1 : 0;
		buffers_only += moves && buffers ? 1 : 0;
		holes += moves ? block.holes : 0;
	}
	std::fprintf(out,
	             "  BLOCK_MOVES: %zu loose blocks, %u of them can be emptied (%u hold only buffers), with %.1f MB of "
	             "holes | of the users %u can move, and stay:",
	             blocks.size(), movable, buffers_only, holes / (1024.0 * 1024.0), stays[0]);
	for (size_t i = 1; i < Names.size(); ++i) {
		std::fprintf(out, " %s %u,", Names[i], stays[i]);
	}
	const auto take = [](uint64_t& counter) {
		return static_cast<unsigned long long>(std::exchange(counter, 0));
	};
	const auto bytes = std::exchange(m_bytes, 0);
	std::fprintf(out,
	             " | moved %llu buffers and %llu images, %.1f MB; %llu blocks ran empty, %llu were left for want of "
	             "room, %llu for one that came to stay, %llu for a failure | compared in all %llu, wrong %llu, NOT "
	             "comparable %llu; old ones overwritten %llu, left as they were %llu\n",
	             take(m_buffers), take(m_images), bytes / (1024.0 * 1024.0), take(m_emptied), take(m_no_room),
	             take(m_came_to_stay), take(m_failed), static_cast<unsigned long long>(m_checks->compared),
	             static_cast<unsigned long long>(m_checks->wrong), static_cast<unsigned long long>(m_checks->skipped),
	             static_cast<unsigned long long>(m_checks->spoiled), static_cast<unsigned long long>(m_checks->left));
}

} // namespace Libs::Graphics

#endif
