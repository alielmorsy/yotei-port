// SPDX-FileCopyrightText: Copyright 2026 TheCruZ and the KytyPS5-GTA contributors
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKSUMMARY_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKSUMMARY_H_

#include "common/slotVector.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace Libs::Graphics {

using ImageId = Common::SlotId;

// What of an image never changes, so a worker may read it.
struct ChunkImage {
	ImageId              id;
	vk::Image            image; // Null (a stencil plane its depth image holds): no barriers.
	vk::ImageAspectFlags aspect;
	ImageSubresources    size; // A volume image has one layer.
	vk::ImageLayout      read_layout = vk::ImageLayout::eShaderReadOnlyOptimal;
};

// In the order they happened. The stitcher hands them on.
struct ChunkToken {
	enum class Kind : uint8_t { ImageLeftRead, MetaFill, AsyncCompute, Create };
	Kind     kind = Kind::Create;
	ImageId  image {};     // ImageLeftRead
	uint64_t address = 0;  // MetaFill, Create
	uint64_t size    = 0;  // MetaFill, Create
	uint32_t value   = 0;  // MetaFill: the fill. AsyncCompute: the caller's.
	bool     in_memory     = false; // MetaFill
	bool     keeps_stencil = false; // MetaFill
};

// A write through these gets no order from a later use of the same kind without a barrier.
inline constexpr vk::AccessFlags2 CHUNK_IMAGE_WRITES = vk::AccessFlagBits2::eTransferWrite |
                                                       vk::AccessFlagBits2::eShaderWrite |
                                                       vk::AccessFlagBits2::eMemoryWrite;

// The rule of Image::GetBarriers.
[[nodiscard]] inline bool NeedsImageBarrier(const VulkanImageState& from, const VulkanImageState& to) {
	return from.layout != to.layout || from.access_mask != to.access_mask ||
	       (static_cast<bool>(from.access_mask & CHUNK_IMAGE_WRITES) &&
	        !(to.by_dispatch && from.by_dispatch));
}

[[nodiscard]] inline bool LeavesReadLayout(const ChunkImage& image, const VulkanImageState& from) {
	return from.layout == image.read_layout && from.access_mask == vk::AccessFlagBits2::eShaderRead;
}

[[nodiscard]] inline vk::ImageMemoryBarrier2
ChunkImageBarrier(const ChunkImage& image, const VulkanImageState& from, const VulkanImageState& to,
                  const vk::ImageSubresourceRange& range) {
	return {.srcStageMask        = from.pl_stage,
	        .srcAccessMask       = from.access_mask,
	        .dstStageMask        = to.pl_stage,
	        .dstAccessMask       = to.access_mask,
	        .oldLayout           = from.layout,
	        .newLayout           = to.layout,
	        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	        .image               = image.image,
	        .subresourceRange    = range};
}

// The one memory barrier of chunks. The stitcher narrows the source stages; a worker cannot, as it
// does not know what came before its chunk.
[[nodiscard]] inline vk::MemoryBarrier2 ChunkMemoryBarrier(
    vk::PipelineStageFlags2 source = vk::PipelineStageFlagBits2::eAllCommands) {
	return {.srcStageMask  = source,
	        .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
	        .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	        .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite};
}

struct ChunkAccess {
	uint64_t address     = 0;
	uint64_t size        = 0;
	uint64_t window      = 0; // BufferCache::DrawWindow of the command.
	bool     write       = false;
	bool     by_dispatch = false;
};

// The accesses since the last memory barrier. As in ComputeGroup, the dispatches of one window may
// overlap whatever they access.
class PendingAccesses {
public:
	[[nodiscard]] bool Conflicts(const ChunkAccess& access) const {
		const auto hits = [&](const Sets& sets) {
			return sets.writes.Intersects(access.address, access.size) ||
			       (access.write && sets.reads.Intersects(access.address, access.size));
		};
		return hits(m_ordered) || hits(m_older) ||
		       (!(access.by_dispatch && access.window == m_window) && hits(m_loose));
	}

	// False: an access that was added before stands for this one too.
	bool Add(const ChunkAccess& access) {
		if (access.by_dispatch && access.window != m_window) {
			m_loose.reads.ForEach([&](uint64_t begin, uint64_t end) { m_older.reads.Add(begin, end - begin); });
			m_loose.writes.ForEach([&](uint64_t begin, uint64_t end) { m_older.writes.Add(begin, end - begin); });
			m_loose.Clear();
			m_window = access.window;
		}
		const auto covered = [&](const Sets& sets) {
			return sets.writes.Contains(access.address, access.size) ||
			       (!access.write && sets.reads.Contains(access.address, access.size));
		};
		if (covered(m_ordered) || (access.by_dispatch && covered(m_loose))) {
			return false;
		}
		auto& sets = access.by_dispatch ? m_loose : m_ordered;
		(access.write ? sets.writes : sets.reads).Add(access.address, access.size);
		return true;
	}

	void Clear() {
		m_ordered.Clear();
		m_older.Clear();
		m_loose.Clear();
		stages = {};
	}

	vk::PipelineStageFlags2 stages; // Of the accesses, for the barrier's source.

private:
	struct Sets {
		RangeSet reads;
		RangeSet writes;
		void     Clear() {
			reads.Clear();
			writes.Clear();
		}
	};
	Sets     m_ordered; // Not by dispatches.
	Sets     m_older;   // By dispatches of earlier windows.
	Sets     m_loose;   // By dispatches of m_window.
	uint64_t m_window = 0;
};

// What to record before a command of a chunk.
struct ChunkBarriers {
	bool                                     memory = false; // ChunkMemoryBarrier().
	std::span<const vk::ImageMemoryBarrier2> images;
};

// What one chunk tells the stitcher. One worker fills it, command by command:
// Begin, the command's uses, End. It reads no shared state.
class ChunkSummary {
public:
	// Empty again, keeping the memory.
	void Clear();

	void Begin(bool by_dispatch, uint64_t window);
	// An argument read of an indirect dispatch is not by a dispatch: give it its own command. A
	// shader that reads by address reads the whole range, 0 to UINT64_MAX.
	void UseBuffer(uint64_t address, uint64_t size, bool write, vk::PipelineStageFlags2 stages);
	// The same arguments as Image::GetBarriers. An image used twice by one command in two states
	// needs End between, as barriers of one call do not order against each other.
	void UseImage(const ChunkImage& image, vk::ImageLayout layout, vk::AccessFlags2 access,
	              vk::PipelineStageFlags2 stages, std::optional<ImageSubresourceRange> range);
	// The barriers live until the next Begin.
	[[nodiscard]] ChunkBarriers End();

	// Bytes the card must have from the CPU before the chunk, if the CPU changed them.
	void NeedsSync(uint64_t address, uint64_t size) { m_syncs.Add(address, size); }
	void Token(const ChunkToken& token) { m_tokens.push_back(token); }
	// The chunk cannot be stitched: its commands are to be recorded the old way.
	void Redo() { m_redo = true; }

private:
	friend class ChunkStitcher;

	struct Slot {
		VulkanImageState first;
		VulkanImageState last;
		uint64_t         first_window  = 0;
		uint64_t         last_window   = 0;
		uint32_t         first_command = 0; // 0: not used by the chunk.
		uint32_t         last_command  = 0;
	};
	struct ImageUse {
		ChunkImage        image;
		bool              split = false; // One slot per level and layer, else one for the whole.
		std::vector<Slot> slots;
	};

	std::vector<ImageUse>                m_images; // The first m_image_count; the rest keep memory.
	size_t                               m_image_count = 0;
	std::vector<uint32_t>                m_image_index; // By ImageId: 1 + place in m_images, or 0.
	std::vector<vk::ImageMemoryBarrier2> m_barriers;    // Of the command.
	std::vector<ChunkAccess>             m_command_uses;
	PendingAccesses                      m_pending;
	std::vector<ChunkAccess>             m_entry; // Before the first memory barrier.
	std::vector<ChunkAccess>             m_exit;  // Since the last one.
	RangeSet                             m_written;
	RangeSet                             m_syncs;
	std::vector<ChunkToken>              m_tokens;
	uint64_t                             m_window          = 0;
	uint32_t                             m_command         = 0; // From 1.
	uint32_t                             m_first_barrier   = 0; // The commands with a memory barrier
	uint32_t                             m_last_barrier    = 0; // before them, or 0.
	bool                                 m_by_dispatch     = false;
	bool                                 m_image_hazard    = false;
	bool                                 m_redo            = false;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKSUMMARY_H_
