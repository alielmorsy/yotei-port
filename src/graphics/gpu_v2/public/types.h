#pragma once

#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace Kyty::GpuV2 {

enum class QueueKind : uint8_t { Graphics = 0, AsyncCompute = 1, Transfer = 2 };

enum class WriteState : uint8_t {
	Prepared   = 0,
	Committed  = 1,
	Submitted  = 2,
	Completed  = 3,
	CpuVisible = 4,
	Retired    = 5,
};

struct GuestRange {
	uint64_t address = 0;
	uint64_t size    = 0;

	[[nodiscard]] constexpr bool Empty() const { return size == 0; }
	// By differences, so ranges that end at the top of the address space do not overflow.
	[[nodiscard]] constexpr bool Overlaps(const GuestRange& other) const {
		if (Empty() || other.Empty()) {
			return false;
		}
		return address <= other.address ? other.address - address < size
		                                : address - other.address < other.size;
	}
	bool operator==(const GuestRange&) const = default;
};

struct BufferBinding {
	uint64_t guest_address = 0;
	uint64_t size          = 0;
	uint32_t binding       = 0;
	bool     writable      = false;

	bool operator==(const BufferBinding&) const = default;
};

struct ImageBinding {
	uint64_t image_id      = 0;
	uint64_t guest_address = 0;
	uint32_t binding       = 0;
	uint32_t sampler_id    = 0;
	bool     writable      = false;

	bool operator==(const ImageBinding&) const = default;
};

inline constexpr uint32_t MAX_BUFFER_BINDINGS = 8;
inline constexpr uint32_t MAX_IMAGE_BINDINGS  = 8;
inline constexpr uint32_t PUSH_CONSTANT_COUNT = 4;
inline constexpr uint32_t HEAP_IMAGE_COUNT    = 4;

struct DrawDesc {
	uint64_t                                       pass_id        = 0;
	uint64_t                                       shader_hash    = 0;
	uint32_t                                       vertex_count   = 0;
	uint32_t                                       instance_count = 1;
	uint32_t                                       buffer_count   = 0;
	uint32_t                                       image_count    = 0;
	std::array<BufferBinding, MAX_BUFFER_BINDINGS> buffers {};
	std::array<ImageBinding, MAX_IMAGE_BINDINGS>   images {};
	uint64_t                                       push_constants[PUSH_CONSTANT_COUNT] {};
	bool                                           use_image_heap = false; // Samples heap_image_indices.
	uint32_t                                       heap_image_indices[HEAP_IMAGE_COUNT] {};
};

struct DispatchDesc {
	uint64_t                                       pass_id        = 0;
	uint64_t                                       shader_hash    = 0;
	uint32_t                                       group_x        = 1;
	uint32_t                                       group_y        = 1;
	uint32_t                                       group_z        = 1;
	uint32_t                                       local_x        = 1;
	uint32_t                                       local_y        = 1;
	uint32_t                                       local_z        = 1;
	bool                                           async_eligible = false;
	uint32_t                                       buffer_count   = 0;
	uint32_t                                       image_count    = 0;
	std::array<BufferBinding, MAX_BUFFER_BINDINGS> buffers {};
	std::array<ImageBinding, MAX_IMAGE_BINDINGS>   images {};
	uint64_t                                       push_constants[PUSH_CONSTANT_COUNT] {};
	uint64_t                                       scalar_publish_addr  = 0; // 0 is none.
	uint32_t                                       scalar_publish_width = 0; // 0, 4 or 8.
};

// Draws with arguments from guest memory: VkDrawIndirectCommand, one every `stride` bytes.
struct IndirectDrawDesc {
	uint64_t                                       pass_id      = 0;
	uint64_t                                       shader_hash  = 0;
	uint64_t                                       args_addr    = 0;
	uint32_t                                       draw_count   = 1; // With count_addr the most of them.
	uint32_t                                       stride       = 16;
	uint64_t                                       count_addr   = 0; // Of a 32-bit count; 0 is none.
	uint32_t                                       buffer_count = 0;
	uint32_t                                       image_count  = 0;
	std::array<BufferBinding, MAX_BUFFER_BINDINGS> buffers {};
	std::array<ImageBinding, MAX_IMAGE_BINDINGS>   images {};
	uint64_t                                       push_constants[PUSH_CONSTANT_COUNT] {};
	bool                                           use_image_heap = false; // Samples heap_image_indices.
	uint32_t                                       heap_image_indices[HEAP_IMAGE_COUNT] {};
};

// Three 32-bit counts at args_addr: groups, or threads to divide by local_* with convert_thread_counts.
struct IndirectDispatchDesc {
	uint64_t                                       pass_id               = 0;
	uint64_t                                       shader_hash           = 0;
	uint64_t                                       args_addr             = 0;
	uint32_t                                       local_x               = 1;
	uint32_t                                       local_y               = 1;
	uint32_t                                       local_z               = 1;
	bool                                           convert_thread_counts = false;
	bool                                           async_eligible        = false;
	uint32_t                                       buffer_count          = 0;
	uint32_t                                       image_count           = 0;
	std::array<BufferBinding, MAX_BUFFER_BINDINGS> buffers {};
	std::array<ImageBinding, MAX_IMAGE_BINDINGS>   images {};
	uint64_t                                       push_constants[PUSH_CONSTANT_COUNT] {};
	uint64_t                                       scalar_publish_addr  = 0; // 0 is none.
	uint32_t                                       scalar_publish_width = 0; // 0, 4 or 8.
};

// A store to guest memory that tells the CPU how far the GPU is.
struct AsyncLabelDesc {
	uint64_t guest_addr    = 0;
	uint64_t value         = 0;
	uint32_t width         = 4;     // 4 or 8.
	bool     after_compute = false; // Hold it until the async compute work before it is done.
};

struct UploadDesc {
	GuestRange range;
	uint64_t   mapping_gen = 0;
};

// These travel through CommandPipe as plain bytes.
static_assert(std::is_trivially_copyable_v<DrawDesc>);
static_assert(std::is_trivially_copyable_v<DispatchDesc>);
static_assert(std::is_trivially_copyable_v<UploadDesc>);
static_assert(std::is_trivially_copyable_v<IndirectDrawDesc>);
static_assert(std::is_trivially_copyable_v<IndirectDispatchDesc>);
static_assert(std::is_trivially_copyable_v<AsyncLabelDesc>);

struct ReadbackResult {
	bool     ok               = false;
	bool     from_scalar_ring = false;
	bool     from_lazy_image  = false;
	uint64_t writer_seq       = 0;
	double   wait_us          = 0.0;
};

struct PassTimingSummary {
	uint64_t  pass_id     = 0;
	uint64_t  shader_hash = 0;
	QueueKind queue       = QueueKind::Graphics;
	uint32_t  invocations = 0;
	double    total_ms    = 0.0;
	double    avg_us      = 0.0;
};

struct CpuStageStat {
	uint64_t samples          = 0;
	double   avg_ns           = 0.0;
	double   max_ns           = 0.0;
	double   est_ms_per_frame = 0.0;
};

inline constexpr uint32_t CPU_STAGE_COUNT = 6; // In the order of CpuStage of telemetry/gpuTimeline.h.

struct BackendStats {
	uint64_t frames           = 0;
	uint64_t draws            = 0;
	uint64_t dispatches       = 0;
	uint64_t async_dispatches = 0;

	double avg_frame_ms    = 0.0;
	double stage_a_ms      = 0.0;
	double stage_b_ms      = 0.0;
	double handover_avg_us = 0.0;

	double gpu_graphics_busy_ms = 0.0;
	double gpu_async_busy_ms    = 0.0;
	double gpu_overlap_ms       = 0.0;
	double gpu_union_busy_ms    = 0.0;
	double gpu_idle_gap_ms      = 0.0;

	uint64_t push_full_count        = 0;
	uint64_t push_incremental_count = 0;
	uint64_t push_skipped_bindings  = 0;
	uint64_t push_verify_mismatches = 0;

	uint64_t warmup_vk_allocs  = 0;
	uint64_t runtime_vk_allocs = 0;
	uint64_t vram_slab_bytes   = 0;
	uint64_t vram_active_bytes = 0;
	uint64_t vram_slack_bytes  = 0;

	uint64_t readback_demand_count     = 0;
	uint64_t readback_scalar_ring_hits = 0;
	uint64_t readback_lazy_promotions  = 0;
	uint64_t readback_stale_rejections = 0;
	double   readback_avg_wait_us      = 0.0;

	std::array<CpuStageStat, CPU_STAGE_COUNT> cpu_stages {};

	uint64_t descriptor_pool_binds  = 0;
	uint64_t image_heap_draws       = 0;
	uint64_t indirect_draws         = 0;
	uint64_t indirect_dispatches    = 0;
	uint64_t async_labels_completed = 0;
	uint64_t upload_ring_bytes      = 0;
	uint64_t upload_ring_waits      = 0;

	std::vector<PassTimingSummary> top_passes;
};

} // namespace Kyty::GpuV2
