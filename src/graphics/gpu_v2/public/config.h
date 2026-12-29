#pragma once

#include <cstdint>

namespace Kyty::GpuV2 {

enum class PushDescriptorMode : uint8_t {
	Off         = 0, // Always push full set-0 bindings.
	Incremental = 1, // Skip unchanged sampled-image/sampler bindings on set 0.
	Verify      = 2, // Push incrementally and compare the resulting state with a full push.
};

// Set by the "gpuBackend" group of config.json and the --gpu-* options, never by the environment.
struct GpuV2Config {
	// Video memory slabs.
	uint32_t device_block_mb     = 16; // 4..64 MiB.
	bool     strict_budget_gc    = true;
	bool     allow_full_kept_cut = true;
	uint32_t vram_budget_mb      = 0; // 0 asks the device for its heap budget.

	// Stage A -> Stage B CommandPipe.
	uint32_t pipe_capacity_mb  = 16;  // Power of two, 1..1024 MiB.
	uint32_t pipe_spin_us      = 100; // Spin before the consumer sleeps.
	bool     pipe_enable_stats = true;

	// Execution and scheduling.
	bool               async_compute        = true;
	PushDescriptorMode push_descriptor_mode = PushDescriptorMode::Incremental;

	// Memory coherence and readbacks.
	bool     lazy_linear_readback = true;
	bool     scalar_publish_ring  = true;
	uint32_t scalar_ring_slots    = 256;

	// Correlated CPU/GPU profiling.
	bool     gpu_profile_groups = true;
	bool     gpu_debug_labels   = false;
	uint32_t cpu_sample_stride  = 64; // Samples 1 in N draws and dispatches; 0 is off.
	bool     enable_validation  = false;
};

} // namespace Kyty::GpuV2
