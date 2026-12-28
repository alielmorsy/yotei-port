// SPDX-FileCopyrightText: Copyright 2026 TheCruZ and the KytyPS5-GTA contributors
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKSTITCHER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKSTITCHER_H_

#include "graphics/host_gpu/renderer/chunkSummary.h"

#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// Address and size.
using ChunkRange = std::pair<uint64_t, uint64_t>;

// What the CPU changed of guest memory that the card does not have yet.
class CpuDirty {
public:
	virtual ~CpuDirty() = default;
	// Appends the changed parts of the range, which count as uploaded from now on.
	virtual void Take(uint64_t address, uint64_t size, std::vector<ChunkRange>& parts) = 0;
};

// What goes between a chunk and the one before it, recorded in this order: the memory barrier, the
// copies of syncs, a barrier of the caller that makes those copies visible to everything, the image
// barriers. The spans live until the next Add.
struct ChunkEdge {
	std::optional<vk::MemoryBarrier2>        memory;
	std::span<const ChunkRange>              syncs;
	std::span<const vk::ImageMemoryBarrier2> images;
	std::span<const ChunkToken>              tokens; // Of the image barriers, then of the chunk.
	bool                                     redo = false;
};

// Takes the chunks one by one, in order. One thread.
class ChunkStitcher {
public:
	explicit ChunkStitcher(CpuDirty& cpu): m_cpu(cpu) {}

	// For a chunk to be redone, only the barrier that goes before the old path. The next chunk
	// gets one too, as the stitcher did not see what the old path did.
	[[nodiscard]] ChunkEdge Add(const ChunkSummary& chunk);

	// What an image is in when no chunk has used it: for a new one, also in a slot of an old one,
	// and after the old path changed it.
	void SetImage(ImageId id, const VulkanImageState& state = {});

	// The CPU has read these bytes back since the card wrote them, so its changes to them are
	// newer and get uploaded again.
	void ForgetCardWrites(uint64_t address, uint64_t size) { m_card_writes.Subtract(address, size); }

private:
	struct Slot {
		VulkanImageState state;
		uint64_t         window = 0;
		uint64_t         chunk  = 0; // Of the last use that no memory barrier follows in its chunk.
	};
	struct ImageState {
		bool              split = false; // parts, else whole.
		Slot              whole;
		std::vector<Slot> parts;
	};

	[[nodiscard]] ImageState& Get(ImageId id);

	CpuDirty&                            m_cpu;
	std::vector<ImageState>              m_images; // By ImageId.
	PendingAccesses                      m_pending;
	RangeSet                             m_card_writes; // Since the CPU's version.
	std::vector<vk::ImageMemoryBarrier2> m_barriers;
	std::vector<ChunkRange>              m_syncs;
	std::vector<ChunkToken>              m_tokens;
	uint64_t                             m_chunk         = 0; // From 1.
	uint64_t                             m_barrier_chunk = 1; // The last with a memory barrier.
	bool                                 m_after_redo    = false;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKSTITCHER_H_
