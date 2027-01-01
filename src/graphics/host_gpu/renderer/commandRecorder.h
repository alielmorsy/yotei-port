#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDRECORDER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDRECORDER_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>

// The driver cost of the render scheduler's Vulkan commands and submissions, moved off the GPU
// thread. From Erlou93/KytyPS5-Yotei 68990911 (GPL-2.0).
//
// - Install() replaces the vkCmd* members of the default Vulkan-Hpp dispatcher.
// - The render scheduler calls Route(buffer) before it begins a command buffer. From then until that
//   buffer is ended, the hooked commands recorded into it are copied (arguments, the arrays and
//   structs they point to) into a ring and a worker thread calls the driver with the copies, in the
//   same order. Then the worker submits the buffer. Commands of any other command buffer (the
//   presentation scheduler's, the readback and upload helper buffers) go straight to the driver.
// - Commands that are not serialized, and everything that could observe or destroy what the ring
//   still references, wait for the worker first (see commandRecorder.cpp).
//
// A tick is given out once its submission is in the ring, which is visible to the worker at once. So
// a wait for a tick needs nothing else, and a finished tick means the worker has passed its commands.
namespace Libs::Graphics::CommandRecorder {

namespace detail {
extern bool g_active; // Between Install() and Shutdown().
void        DrainBeforeDestroySlow();
} // namespace detail

[[nodiscard]] inline bool Enabled() noexcept {
	return detail::g_active;
}

// Installs the hooks and starts the worker. Call right after
// VULKAN_HPP_DEFAULT_DISPATCHER.init(device), before any other thread records commands.
void Install();

// Stops the worker. Call once the renderer is gone, before the device is.
void Shutdown();

// Commands recorded into `buffer` go to the ring from now on, until vkEndCommandBuffer. The calling
// thread is the one that records.
void Route(vk::CommandBuffer buffer);
// The same for a second buffer that is open beside it. The ring keeps the order of both.
void RouteBeside(vk::CommandBuffer buffer);

// The worker calls `submit` with a copy of `data`, after everything appended before.
void EnqueueSubmit(void (*submit)(const void* data), const void* data, size_t bytes);

// Same, with an array of command buffers copied into the packet.
void EnqueueSubmit(void (*submit)(const void* data, const vk::CommandBuffer* buffers,
                                  uint32_t count),
                   const void* data, size_t bytes, std::span<const vk::CommandBuffer> buffers);

// Resets `pool` on the worker thread in ring order, without draining the ring.
void ResetCommandPool(vk::Device device, vk::CommandPool pool,
                      vk::CommandPoolResetFlags flags = {});

// Waits until the worker made every submission appended so far. Queue calls that rely on them, by
// order on the queue or by a semaphore they signal, call this BEFORE they take the queue mutex,
// which the worker takes to submit.
void SyncQueue();

// The submissions appended so far, for SyncQueue(submits), which waits for just those on any thread.
// Both do nothing while commands go straight to the driver.
[[nodiscard]] uint64_t Submits();
void                   SyncQueue(uint64_t submits);

// Before a library records into `buffer` with driver functions of its own.
void DrainForDirect(vk::CommandBuffer buffer);

// Before a resource is destroyed other than through the dispatcher (VMA's buffers and images): an
// appended command may still name it. Not under the queue mutex, as any vkDestroy*.
inline void DrainBeforeDestroy() {
	if (detail::g_active) {
		detail::DrainBeforeDestroySlow();
	}
}

// While one lives, what the calling thread destroys was released by a tick that finished, so the
// worker has passed every command that names it, and destroying waits for nothing.
class FinishedWork {
public:
	explicit FinishedWork(bool finished = true);
	~FinishedWork();
	KYTY_CLASS_NO_COPY(FinishedWork);

private:
	bool m_outer;
};

// While one lives, the calling thread's pool calls are on pools whose buffers the worker never records,
// so they wait for nothing.
class OwnPools {
public:
	OwnPools();
	~OwnPools();
	KYTY_CLASS_NO_COPY(OwnPools);

private:
	bool m_outer;
};

// Binds the pipeline that `wait(pipeline)` returns. Where commands are recorded by the worker, it is
// the worker that waits, so the caller goes on while the pipeline is built. `pipeline` must live until
// the worker has passed the bind.
void BindWhenReady(vk::CommandBuffer buffer, vk::PipelineBindPoint point,
                   VkPipeline (*wait)(const void* pipeline), const void* pipeline);

// The calling thread waited for a pipeline that the driver cache had.
void NoteLoadWait(uint64_t ns) noexcept;
struct LoadWaits {
	uint64_t recording_ns  = 0; // The worker, or whoever records without one.
	uint64_t gpu_thread_ns = 0; // The GPU thread itself, or for the worker while that waited.
};
// Of all threads since the last call.
[[nodiscard]] LoadWaits TakeLoadWaits() noexcept;

// Writes `set`, which no unfinished submission uses, and binds it as set 0. In a routed buffer the
// worker does both, in their place among the commands. What the writes name lives as long as what a
// recorded command names. KYTY_RECORD_SET_WRITES=0: the calling thread writes the set, as before.
void WriteAndBindSet(vk::Device device, vk::CommandBuffer buffer, vk::PipelineBindPoint point,
                     vk::PipelineLayout layout, vk::DescriptorSet set,
                     std::span<const vk::WriteDescriptorSet> writes);

// One write of a pipeline's descriptor set, without what it names.
struct SetWrite {
	uint32_t           binding = 0;
	uint32_t           count   = 0;
	vk::DescriptorType type    = vk::DescriptorType::eSampler;
};

// What one descriptor of such a write names; the type of the write tells which.
union DescriptorInfo {
	vk::DescriptorImageInfo  image;
	vk::DescriptorBufferInfo buffer;
};

// KYTY_RECORD_BUILD_WRITES=0 leaves BuildAndBindSet out, so the calling thread makes the Vulkan writes of
// each draw and dispatch. 2 makes them there as well and counts the ones that differ. Not constant for the
// tests.
inline int g_record_build_writes = [] {
	const char* value = std::getenv("KYTY_RECORD_BUILD_WRITES");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Binds set 0 with a packet that holds `writes` and the infos of their descriptors, one write after the
// other. `fill(source, infos)` stores those and returns the end; it must record nothing. The worker makes
// the Vulkan writes, then pushes them, or with a set does what WriteAndBindSet does. `expected` is empty,
// or the same writes to compare with. False: nothing was done, the caller binds the set another way.
[[nodiscard]] bool BuildAndBindSet(vk::Device device, vk::CommandBuffer buffer,
                                   vk::PipelineBindPoint point, vk::PipelineLayout layout,
                                   vk::DescriptorSet set, std::span<const SetWrite> writes,
                                   DescriptorInfo* (*fill)(const void* source, DescriptorInfo* infos),
                                   const void*                             source,
                                   std::span<const vk::WriteDescriptorSet> expected);

// The same with the infos at hand, for a buffer that is not routed: the calling thread makes the writes.
void BindSet(vk::Device device, vk::CommandBuffer buffer, vk::PipelineBindPoint point, vk::PipelineLayout layout,
             vk::DescriptorSet set, std::span<const SetWrite> writes, const DescriptorInfo* infos);

struct BuiltSets {
	uint64_t sets  = 0; // Bound by BuildAndBindSet.
	uint64_t wrong = 0; // Writes that were not as expected.
};
// Since the start. On the recording thread.
[[nodiscard]] BuiltSets GetBuiltSets() noexcept;

// The counters since the last call. On the recording thread.
void Print(FILE* out, double seconds, uint64_t frames);

} // namespace Libs::Graphics::CommandRecorder

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDRECORDER_H_
