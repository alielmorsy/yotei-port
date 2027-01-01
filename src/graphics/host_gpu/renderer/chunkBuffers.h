// SPDX-FileCopyrightText: Copyright 2026 TheCruZ and the KytyPS5-GTA contributors
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKBUFFERS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKBUFFERS_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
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

// What a secondary buffer has to know of the pass it runs in. Any pass with the same will do.
struct PassFormats {
	// Of the views that the pass binds, not of the pipelines. Undefined where it binds none.
	std::array<vk::Format, RENDER_COLOR_ATTACHMENTS_MAX> colors {};
	uint32_t                                             color_count = 0;
	vk::Format                                           depth       = vk::Format::eUndefined;
	vk::Format                                           stencil     = vk::Format::eUndefined;
	vk::SampleCountFlagBits                              samples     = vk::SampleCountFlagBits::e1;
	// The flags of an occlusion query that the scheduler's buffer may have open around the secondary one, for
	// which the device needs inherited_queries_enabled. Without one, the worker may begin and end its own.
	std::optional<vk::QueryControlFlags>                 open_query;
};

// The command buffers that worker threads record themselves, straight with the driver: primary ones for
// CommandScheduler::PlaceBuffers, and primary or secondary ones for CommandScheduler::RunInPass, as the pass
// asks for (CommandBuffer::Pieces). Each worker has pools of its own, which no other thread touches; the
// others only tell a pool which submission took its buffers.
class ChunkBuffers {
public:
	static constexpr uint32_t BuffersPerPool = 32;

	struct Pool;
	// A finished buffer. Each goes to Release once, which the scheduler does for those placed or run.
	struct Buffer {
		vk::CommandBuffer command;
		Pool*             pool = nullptr;
	};

	// All buffers are of one level. Secondary ones need maintenance7_enabled.
	ChunkBuffers(GraphicContext& graphics, MasterSemaphore& master, uint32_t workers,
	             vk::CommandBufferLevel level = vk::CommandBufferLevel::ePrimary);
	// Once the workers are gone and what was placed is submitted. Waits for those submissions.
	~ChunkBuffers();
	KYTY_CLASS_NO_COPY(ChunkBuffers);

	// All on the thread of worker `worker` only, which has at most one buffer open. Begin is for primary
	// buffers outside of passes. Those of BeginInPass begin inside the pass, with nothing bound or set.
	[[nodiscard]] vk::CommandBuffer Begin(uint32_t worker);
	// Secondary ones.
	[[nodiscard]] vk::CommandBuffer BeginInPass(uint32_t worker, const PassFormats& pass);
	// Primary ones, which fit only the pass that began with this state, see CommandBuffer::PassState. If that one
	// clears, they do not fit what goes on with it after a submission.
	[[nodiscard]] vk::CommandBuffer BeginInPass(uint32_t worker, const RenderState& pass);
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
		bool                               resumed = false; // The open buffer goes on with a pass.
	};

	[[nodiscard]] vk::CommandBuffer Open(uint32_t worker, const vk::CommandBufferBeginInfo& begin);
	void                            NextPool(Worker& worker);

	GraphicContext&              m_graphics;
	MasterSemaphore&             m_master;
	const vk::CommandBufferLevel m_level;
	std::vector<Worker>          m_workers;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CHUNKBUFFERS_H_
