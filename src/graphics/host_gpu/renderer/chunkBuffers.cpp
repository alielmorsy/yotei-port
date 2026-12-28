// SPDX-FileCopyrightText: Copyright 2026 TheCruZ and the KytyPS5-GTA contributors
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/host_gpu/renderer/chunkBuffers.h"

#include "common/assert.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include <array>
#include <atomic>

namespace Libs::Graphics {

struct ChunkBuffers::Pool {
	vk::CommandPool                               pool = nullptr;
	std::array<vk::CommandBuffer, BuffersPerPool> buffers {};
	uint32_t                                      used = 0; // Handed out; the worker's.
	std::atomic<uint32_t>                         released {0};
	std::atomic<uint64_t>                         tick {0}; // Of the last submission that took one.
};

ChunkBuffers::ChunkBuffers(GraphicContext& graphics, MasterSemaphore& master, uint32_t workers)
    : m_graphics(graphics), m_master(master), m_workers(workers) {}

ChunkBuffers::~ChunkBuffers() {
	const CommandRecorder::OwnPools own;
	for (auto& worker: m_workers) {
		for (auto& pool: worker.pools) {
			m_master.Wait(pool->tick.load(std::memory_order_acquire));
			m_graphics.device.destroyCommandPool(pool->pool, nullptr);
		}
	}
}

vk::CommandBuffer ChunkBuffers::Begin(uint32_t worker) {
	auto& own = m_workers[worker];
	if (own.pools.empty() || own.pools[own.active]->used == BuffersPerPool) [[unlikely]] {
		NextPool(own);
	}
	auto&      pool    = *own.pools[own.active];
	const auto command = pool.buffers[pool.used++];

	const vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	RequireVulkanSuccess(command.begin(&begin), "begin chunk commands");
	return command;
}

ChunkBuffers::Buffer ChunkBuffers::End(uint32_t worker) {
	auto&      own     = m_workers[worker];
	auto&      pool    = *own.pools[own.active];
	const auto command = pool.buffers[pool.used - 1u];
	RequireVulkanSuccess(command.end(), "end chunk commands");
	return {command, &pool};
}

void ChunkBuffers::Release(const Buffer& buffer, uint64_t tick) {
	if (tick != 0) { // Only the thread that submits has ticks, and they only grow.
		buffer.pool->tick.store(tick, std::memory_order_relaxed);
	}
	buffer.pool->released.fetch_add(1, std::memory_order_release);
}

uint32_t ChunkBuffers::Resets(uint32_t worker) const {
	return m_workers[worker].resets;
}

void ChunkBuffers::NextPool(Worker& worker) {
	// The recorder's thread may be far behind, or wait for a pipeline; these pools are not its concern.
	const CommandRecorder::OwnPools own;
	m_master.Refresh();
	const auto count = worker.pools.size();
	for (size_t offset = 1; offset <= count; ++offset) {
		const auto index = (worker.active + offset) % count;
		auto&      pool  = *worker.pools[index];
		if (pool.released.load(std::memory_order_acquire) == pool.used &&
		    m_master.IsFree(pool.tick.load(std::memory_order_relaxed))) {
			RequireVulkanSuccess(m_graphics.device.resetCommandPool(pool.pool, {}),
			                     "reset chunk command pool");
			pool.used = 0;
			pool.released.store(0, std::memory_order_relaxed);
			pool.tick.store(0, std::memory_order_relaxed);
			worker.active = index;
			worker.resets++;
			return;
		}
	}
	// Never waits: what it would wait for may not be submitted before this worker's next buffer is.
	auto pool = std::make_unique<Pool>();

	const vk::CommandPoolCreateInfo create {.flags = vk::CommandPoolCreateFlagBits::eTransient,
	                                        .queueFamilyIndex = m_graphics.queue_family};
	RequireVulkanSuccess(m_graphics.device.createCommandPool(&create, nullptr, &pool->pool),
	                     "create chunk command pool");
	const vk::CommandBufferAllocateInfo allocate {.commandPool = pool->pool,
	                                              .level = vk::CommandBufferLevel::ePrimary,
	                                              .commandBufferCount = BuffersPerPool};
	RequireVulkanSuccess(m_graphics.device.allocateCommandBuffers(&allocate, pool->buffers.data()),
	                     "allocate chunk command buffers");
	worker.pools.push_back(std::move(pool));
	worker.active = count;
}

} // namespace Libs::Graphics
