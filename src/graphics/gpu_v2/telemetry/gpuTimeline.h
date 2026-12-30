#pragma once

#include "graphics/gpu_v2/device/vkDevice.h"
#include "graphics/gpu_v2/public/config.h"
#include "graphics/gpu_v2/public/types.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

namespace Kyty::GpuV2 {

// Half-open, in ticks of the device.
struct TickInterval {
	int64_t begin = 0;
	int64_t end   = 0;
};

struct QueueSweep {
	int64_t graphics = 0;
	int64_t async    = 0;
	int64_t overlap  = 0;
	int64_t busy     = 0; // Either of them, each moment once.
	int64_t idle     = 0; // Neither.
};

// Covers [from, to). The intervals may overlap each other and need no order.
QueueSweep SweepQueues(const std::vector<TickInterval>& graphics, const std::vector<TickInterval>& async,
                       int64_t from, int64_t to);

// Sums over all collected frames: divide by frames_collected for one frame.
struct TimelineTotals {
	double   graphics_busy_ms = 0.0;
	double   async_busy_ms    = 0.0;
	double   overlap_ms       = 0.0;
	double   union_busy_ms    = 0.0;
	double   idle_gap_ms      = 0.0; // Between the first and the last command buffer, also between frames.
	uint64_t frames_collected = 0;
	// Not timed: beyond the 256 command buffers in flight for each queue or the 1024 spans in one of them, or
	// without a result.
	uint64_t dropped_command_buffers = 0;
	uint64_t dropped_spans           = 0;
	// The most expensive first, at most 32. A span inside another counts in both.
	std::vector<PassTimingSummary> top_passes;
};

// Times command buffers and spans in them on the queue that runs them, graphics or async compute, each with
// a query pool of its own. Transfer command buffers only get labels. Thread-safe, but a command buffer
// belongs to one thread at a time, as always in Vulkan.
//
// Both queues are compared on one clock. Vulkan does not promise that, but the drivers of NVIDIA and AMD
// count both with the clock of the card.
class GpuTimelineProfiler {
public:
	static constexpr uint32_t NoSpan = UINT32_MAX;

	GpuTimelineProfiler() = default;
	~GpuTimelineProfiler() { Shutdown(); }
	GpuTimelineProfiler(const GpuTimelineProfiler&)            = delete;
	GpuTimelineProfiler& operator=(const GpuTimelineProfiler&) = delete;

	bool Initialize(VkDeviceContext& vk, const GpuV2Config& cfg, std::string* err);
	// Before the device's, with the GPU idle.
	void Shutdown();

	void BeginFrame(uint64_t frame_index);
	// Right after vkBeginCommandBuffer, outside of a render pass.
	void BeginCommandBuffer(QueueKind queue, VkCommandBuffer cmd);
	// `label` may be null. Every BeginSpan needs its EndSpan, also when it returns NoSpan.
	uint32_t BeginSpan(QueueKind queue, VkCommandBuffer cmd, uint64_t pass_id, uint64_t shader_hash,
	                   const char* label);
	void     EndSpan(QueueKind queue, VkCommandBuffer cmd, uint32_t span_id);
	// For a host with thousands of draws and dispatches: one span for each run of calls with the same
	// pass_id, from the first of them to the next run or the end of the command buffer. Returns NoSpan; its
	// EndSpan closes only the label. Not to be mixed with BeginSpan in one command buffer.
	uint32_t BeginGroup(QueueKind queue, VkCommandBuffer cmd, uint64_t pass_id, uint64_t shader_hash,
	                    const char* label);
	// Right before vkEndCommandBuffer. The tick exists only after the submission: pass 0 here and call
	// SetSubmittedTick then. One known ahead (SubmittedTimeline + 1, with a single submitting thread) also does.
	void EndCommandBuffer(QueueKind queue, VkCommandBuffer cmd, uint64_t submitted_tick);
	// With what SubmitGraphics or SubmitCompute returned. 0, a failed submission, drops the command buffer.
	void SetSubmittedTick(QueueKind queue, VkCommandBuffer cmd, uint64_t tick);

	// Never waits. After WaitIdle it collects everything submitted.
	void           CollectCompleted();
	// The same for command buffers that the host submits: the completed ticks of its own timelines, which
	// SetSubmittedTick named.
	void CollectCompleted(uint64_t completed_gfx_tick, uint64_t completed_compute_tick);
	TimelineTotals GetTotals() const;

private:
	static constexpr uint32_t SlotCount   = 256;
	static constexpr uint32_t MaxSpans    = 1024;
	static constexpr uint32_t SlotQueries = 2 + 2 * MaxSpans;
	static constexpr size_t   TopPasses   = 32;

	enum class SlotState : uint8_t { Free, Recording, Ended, Submitted };
	struct Span {
		uint64_t pass_id     = 0;
		uint64_t shader_hash = 0;
	};
	struct Slot {
		SlotState         state = SlotState::Free;
		VkCommandBuffer   cmd   = VK_NULL_HANDLE;
		uint64_t          tick  = 0;
		uint64_t          frame = 0; // Counted by BeginFrame.
		std::vector<Span> spans;
		uint32_t          group = NoSpan; // The span of BeginGroup that is open.
	};
	struct Queue {
		VkQueryPool                 pool = VK_NULL_HANDLE; // Null: this queue is not timed.
		std::array<Slot, SlotCount> slots;
		std::vector<TickInterval>   pending; // Collected, but not yet in m_swept.
		int64_t                     last_begin = 0;
		bool                        collected  = false;
	};
	struct Frame {
		uint32_t outstanding = 0;
		bool     used        = false;
		bool     counted     = false;
	};
	struct PassTotal {
		uint64_t count = 0;
		int64_t  ticks = 0;
	};

	Queue* TimedQueue(QueueKind queue);
	Slot*  FindSlot(Queue& queue, VkCommandBuffer cmd, SlotState state);
	void   Release(Slot& slot);
	void   BeginLabel(VkCommandBuffer cmd, const char* label);
	void   CloseGroup(Queue& queue, Slot& slot);
	void   Collect();
	void   CollectSlot(QueueKind kind, Queue& queue, uint32_t index);
	void   CountFrames();
	void   Sweep();
	int64_t Extend(uint64_t raw);

	static uint32_t FirstQuery(uint32_t slot) { return slot * SlotQueries; }

	VkDeviceContext* m_vk     = nullptr;
	bool             m_labels = false;
	bool             m_timed  = false; // Set before other threads call: without it nothing takes m_mutex.
	double           m_ms     = 0.0; // Of one tick.
	uint64_t         m_mask   = 0;   // Valid bits of the timestamps of both queues.

	mutable std::mutex    m_mutex;
	std::array<Queue, 2>  m_queues;
	std::array<uint64_t, 2> m_host_completed {};
	std::vector<uint64_t> m_results;

	std::deque<Frame> m_frames; // Not counted yet, and the current one.
	uint64_t          m_first_frame = 0; // Of m_frames.
	uint64_t          m_frame_count = 0;

	bool       m_has_ticks = false;
	uint64_t   m_last_raw  = 0;
	int64_t    m_last_tick = 0;
	bool       m_has_swept = false;
	int64_t    m_swept_to  = 0;
	QueueSweep m_swept;

	uint64_t m_dropped_commands = 0;
	uint64_t m_dropped_spans    = 0;
	std::map<std::tuple<QueueKind, uint64_t, uint64_t>, PassTotal> m_passes;
};

enum class CpuStage : uint8_t {
	CleanLookup,
	SlowLookupUpload,
	BarrierTransition,
	DescriptorPrep,
	PayloadFill,
	SubmitRecord,
	Count
};

struct CpuStageSummary {
	struct Stage {
		uint64_t samples          = 0;
		double   avg_ns           = 0.0;
		double   max_ns           = 0.0;
		double   est_ms_per_frame = 0.0; // The samples times the stride.
	};
	std::array<Stage, static_cast<size_t>(CpuStage::Count)> stages {};
	uint64_t                                                frames          = 0;
	uint64_t                                                handovers       = 0;
	double                                                  handover_avg_us = 0.0;
	double                                                  handover_max_us = 0.0;
};

// Picks one of every `stride` draws and dispatches. Each frame begins at another one, and after `stride`
// frames every place had its turn, so a pass at a fixed place is neither always nor never picked.
// BeginFrame belongs to one thread, the rest to any.
class CpuStageSampler {
public:
	void Initialize(const GpuV2Config& cfg);
	void BeginFrame(uint64_t frame_index);

	bool ShouldSample(uint64_t op_index) const {
		return m_stride != 0 && (op_index + m_phase.load(std::memory_order_relaxed)) % m_stride == 0;
	}
	void            RecordStageNs(CpuStage stage, uint64_t ns);
	void            RecordHandoverNs(uint64_t ns); // From the push of a packet to its execution.
	CpuStageSummary GetSummary() const;

private:
	struct Total {
		std::atomic<uint64_t> count = 0;
		std::atomic<uint64_t> ns    = 0;
		std::atomic<uint64_t> max   = 0;

		void Add(uint64_t value);
		void Clear();
	};

	uint32_t              m_stride = 0;
	uint32_t              m_step   = 1; // No common divisor with the stride.
	std::atomic<uint32_t> m_phase  = 0;
	std::atomic<uint64_t> m_frames = 0;
	// Stages come from Stage A, handovers from Stage B: not in one cache line.
	alignas(64) std::array<Total, static_cast<size_t>(CpuStage::Count)> m_stages;
	alignas(64) Total m_handover;
};

} // namespace Kyty::GpuV2
