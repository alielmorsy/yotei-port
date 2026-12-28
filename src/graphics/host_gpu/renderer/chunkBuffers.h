// SPDX-FileCopyrightText: Copyright 2026 TheCruZ and the KytyPS5-GTA contributors
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKBUFFERS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKBUFFERS_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class MasterSemaphore;

// KYTY_CHUNKS: 0 off (the default), 1 worker threads record chunks of commands into command buffers of
// their own, 2 the same checked against the old path. Nothing in the game's path asks yet.
inline const int g_chunks = [] {
	const char* value = std::getenv("KYTY_CHUNKS");
	return value == nullptr ? 0 : std::clamp(std::atoi(value), 0, 2);
}();

// The command buffers that worker threads record themselves, straight with the driver, for
// CommandScheduler::PlaceBuffers. Each worker has pools of its own, which no other thread touches; the
// others only tell a pool which submission took its buffers.
class ChunkBuffers {
public:
	static constexpr uint32_t BuffersPerPool = 32;

	struct Pool;
	// A finished buffer. Each goes to Release once, which the scheduler does for those placed.
	struct Buffer {
		vk::CommandBuffer command;
		Pool*             pool = nullptr;
	};

	ChunkBuffers(GraphicContext& graphics, MasterSemaphore& master, uint32_t workers);
	// Once the workers are gone and what was placed is submitted. Waits for those submissions.
	~ChunkBuffers();
	KYTY_CLASS_NO_COPY(ChunkBuffers);

	// Both on the thread of worker `worker` only, which has at most one buffer open.
	[[nodiscard]] vk::CommandBuffer Begin(uint32_t worker);
	[[nodiscard]] Buffer            End(uint32_t worker);
	// The submission of `tick` takes the buffer, or with 0 nothing ever will.
	static void Release(const Buffer& buffer, uint64_t tick);
	// How often the worker reset a pool. On its thread, or once it is gone.
	[[nodiscard]] uint32_t Resets(uint32_t worker) const;

private:
	struct alignas(64) Worker {
		std::vector<std::unique_ptr<Pool>> pools;
		size_t                             active = 0; // Of pools, the one handing out buffers.
		uint32_t                           resets = 0;
	};

	void NextPool(Worker& worker);

	GraphicContext&     m_graphics;
	MasterSemaphore&    m_master;
	std::vector<Worker> m_workers;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKBUFFERS_H_
