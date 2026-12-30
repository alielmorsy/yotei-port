#pragma once

#include "graphics/gpu_v2/public/config.h"
#include "graphics/gpu_v2/public/types.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// The handles as vulkan_core.h declares them: this header pulls in no Vulkan, so that it fits beside
// both vulkan.hpp and vkDevice.h.
typedef struct VkCommandBuffer_T*  VkCommandBuffer;
typedef struct VkPipelineLayout_T* VkPipelineLayout;
struct VkWriteDescriptorSet;

namespace Libs::Graphics {
struct GraphicContext;
}
namespace Common {
class Mutex;
}

namespace Kyty::GpuV2 {

// The V2 modules on the emulator's own Vulkan device. Thread-safe, but a command buffer belongs to one
// thread at a time, as always in Vulkan. While not IsReady(), nothing but Initialize does anything, and
// FilterPushWrites hands back every write.
class GpuV2Adapter {
public:
	GpuV2Adapter();
	~GpuV2Adapter();
	GpuV2Adapter(const GpuV2Adapter&)            = delete;
	GpuV2Adapter& operator=(const GpuV2Adapter&) = delete;

	// `graphics` outlives the adapter. Call after CommandRecorder::Install, so that the commands of the
	// adapter go the way of all others.
	// `host_ticks` gives the completed ticks of the host's two timelines, from any thread.
	bool Initialize(Libs::Graphics::GraphicContext& graphics, const GpuV2Config& cfg, std::string* err = nullptr,
	                std::function<void(uint64_t& gfx_done, uint64_t& compute_done)> host_ticks = {});
	// The host's lock of the queue that commands of `kind` go to.
	static Common::Mutex& QueueMutex(Libs::Graphics::GraphicContext& graphics, const GpuV2Config& cfg,
	                                 QueueKind kind);
	// Whether spans are timed or labelled: without it, BeginSpan and EndSpan need no call.
	[[nodiscard]] bool Spans() const noexcept { return m_spans; }
	// With the GPU idle. Leaves the device alive.
	void Shutdown();
	[[nodiscard]] bool               IsReady() const noexcept;
	[[nodiscard]] const GpuV2Config& Config() const noexcept;
	void                             LogStartupBanner(std::FILE* out = stderr) const;

	// GPU timeline. `queue` is Graphics or AsyncCompute.
	void BeginFrame(uint64_t frame_index);
	// Right after vkBeginCommandBuffer, outside of a render pass.
	void BeginCommandBuffer(QueueKind queue, VkCommandBuffer cmd);
	// `label` may be null. Every BeginSpan needs its EndSpan. Calls in a row with the same pass_id are timed
	// as one, see GpuTimelineProfiler::BeginGroup.
	uint32_t BeginSpan(QueueKind queue, VkCommandBuffer cmd, uint64_t pass_id, uint64_t shader_hash,
	                   const char* label);
	void     EndSpan(QueueKind queue, VkCommandBuffer cmd, uint32_t span_id);
	// Right before vkEndCommandBuffer. SetSubmittedTick has to follow.
	void EndCommandBuffer(QueueKind queue, VkCommandBuffer cmd);
	// The tick of the host's timeline of that queue which the submission signals; 0: it failed.
	void SetSubmittedTick(QueueKind queue, VkCommandBuffer cmd, uint64_t tick);
	// With the completed ticks of the same two host timelines. Never waits. Also tells the coherence mirror.
	void CollectTimeline(uint64_t completed_gfx_tick, uint64_t completed_compute_tick);
	// GPU_V2_TIMELINE, GPU_V2_CPU, GPU_V2_PUSH and GPU_V2_COHERENCE, over everything so far.
	void PrintReport(std::FILE* out, uint64_t frames);

	// CPU stage sampler. Stages: 0 CleanLookup, 1 SlowLookupUpload, 2 BarrierTransition, 3 DescriptorPrep,
	// 4 PayloadFill, 5 SubmitRecord.
	[[nodiscard]] bool ShouldSampleCpu(uint64_t op_index) const noexcept;
	void               RecordCpuStageNs(uint32_t stage_index, uint64_t ns);
	void               RecordHandoverNs(uint64_t ns);

	// Set-0 push descriptors. All pushes of set 0 of a command buffer go through FilterPushWrites, or
	// InvalidatePushState follows.
	void OnCommandBufferBegin(VkCommandBuffer cmd);
	void InvalidatePushState(VkCommandBuffer cmd, bool is_compute);
	// `full_writes` holds every binding the shader uses, whole arrays. Fills `out_writes` with what to push,
	// which borrows the info pointers of `full_writes`, and returns false if that is nothing. A command buffer
	// without OnCommandBufferBegin gets everything.
	bool FilterPushWrites(VkCommandBuffer cmd, bool is_compute, VkPipelineLayout layout,
	                      const VkWriteDescriptorSet* full_writes, uint32_t full_count,
	                      std::vector<VkWriteDescriptorSet>& out_writes);

	// Coherence mirror: follows what the emulator does with guest memory, and changes nothing there.
	void OnMapMemory(uint64_t vaddr, uint64_t size);
	void OnUnmapMemory(uint64_t vaddr, uint64_t size);
	void OnCpuWrite(uint64_t vaddr, uint64_t size);
	// A write of a submission with `tick`, of the host's timeline of `queue`.
	void OnGpuWrite(uint64_t vaddr, uint64_t size, QueueKind queue, uint64_t tick);
	void OnGpuComplete(QueueKind queue, uint64_t completed_tick);
	// Whether no GPU write known here is unresolved. A mirror sees no readbacks, so only a CPU store or an unmap
	// resolves one.
	[[nodiscard]] bool IsPageSafeToExpose(uint64_t page_base, uint64_t page_size) const;

	struct Impl;

private:
	std::unique_ptr<Impl> m_impl;
	bool                  m_spans = false;
};

} // namespace Kyty::GpuV2
