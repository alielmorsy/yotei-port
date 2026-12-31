#pragma once

#include "graphics/gpu_v2/adapter/gpuV2Adapter.h"
#include "graphics/gpu_v2/device/vkDevice.h"
#include "graphics/gpu_v2/exec/pushDescriptorTracker.h"
#include "graphics/gpu_v2/memory/coherenceTracker.h"
#include "graphics/gpu_v2/memory/readbackManager.h"
#include "graphics/gpu_v2/telemetry/gpuTimeline.h"

#include <atomic>
#include <mutex>
#include <unordered_map>

namespace Kyty::GpuV2 {

struct GpuV2Adapter::Impl {
	GpuV2Config     cfg;
	VkDeviceContext vk;
	// After the device, so that it goes first.
	GpuTimelineProfiler timeline;
	CpuStageSampler     cpu;
	CoherenceTracker    coherence;
	ReadbackManager     readback;
	bool                ready = false;

	std::mutex                                                 push_mutex;
	std::unordered_map<VkCommandBuffer, PushDescriptorTracker> push;
	PushStats                                                  push_dropped; // Of trackers no longer in `push`.

	// The last ticks of CollectTimeline.
	std::atomic<uint64_t> collected_gfx     = 0;
	std::atomic<uint64_t> collected_compute = 0;

	std::atomic<uint64_t> maps       = 0;
	std::atomic<uint64_t> unmaps     = 0;
	std::atomic<uint64_t> cpu_writes = 0;
	std::atomic<uint64_t> gpu_writes = 0;
	// Until the first GPU write there is nothing to track, and the guest's threads take no lock.
	std::atomic<bool> has_gpu_writes = false;

	// What gpuV2Adapter.cpp, which sees the emulator's device, hands over.
	bool Initialize(const ExternalVkDevice& ext, const GpuV2Config& config, std::string* err);
};

} // namespace Kyty::GpuV2
