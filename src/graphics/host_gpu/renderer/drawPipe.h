#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPIPE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPIPE_H_

#include "common/common.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stop_token>
#include <thread>

namespace Libs::Graphics {

// Two-stage Stage A -> Stage B draw/dispatch pipeline (docs/DRAWPIPE-DESIGN.md).
//
// Stage A (GuestGpu::ThreadRun) decodes PM4, tracks live registers and dirty masks, and writes
// 64-byte-aligned delta packets into this SPSC ring.
// Stage B (DrawPipe::Run) exclusively owns ALL shared renderer caches, barriers, CommandScheduler,
// and CommandRecorder while packets are in flight.
// Any non-pipelined operation on Stage A calls Drain() first, regaining exclusive ownership once
// Stage B has consumed every committed packet.
class DrawPipe final {
public:
	static constexpr uint64_t DefaultCapacity = 16ull << 20; // 16 MiB, power of two.

	using Handler    = void (*)(void* context, const uint8_t* packet, uint32_t size);
	using ThreadHook = void (*)(void* context);

	// Why Stage A drained: 0..255 are PM4 opcodes, 256+ are named reasons.
	enum Reason : uint32_t {
		ReasonGuestRequest = 256,
		ReasonQueueSwitch,
		ReasonSubmissionEnd,
		ReasonIndirectDraw,
		ReasonIndirectDispatch,
		ReasonShutdown,
		ReasonOther,
		NumReasons,
	};

	struct StatsSnapshot {
		uint64_t packets        = 0;
		uint64_t drains         = 0;
		uint64_t drain_ns       = 0;
		uint64_t space_wait_ns  = 0;
		uint64_t stage_b_busy_ns = 0;
	};

	// KYTY_DRAW_PIPE=1 enables the pipeline; defaults to 0 (off).
	[[nodiscard]] static bool Wanted() noexcept;
	// KYTY_DRAW_PIPE_DISPATCH=0 keeps DispatchDirect on Stage A; defaults to 1 when pipe is on.
	[[nodiscard]] static bool PipelinedDispatchesWanted() noexcept;
	// True only on Stage B's worker thread.
	[[nodiscard]] static bool OnStageB() noexcept;

	DrawPipe(Handler handler, void* context, ThreadHook on_start = nullptr,
	         ThreadHook on_stop = nullptr, uint64_t capacity = DefaultCapacity);
	~DrawPipe();
	KYTY_CLASS_NO_COPY(DrawPipe);

	// Stage A: reserves a 64-byte-aligned slot holding `payload_size` bytes, valid until Commit().
	[[nodiscard]] uint8_t* Begin(uint32_t payload_size);
	// Stage A: publishes the packet reserved by Begin() to Stage B.
	void                   Commit(uint32_t payload_size);
	// Stage A: waits until Stage B has processed every committed packet.
	void                   Drain(uint32_t reason = ReasonOther);
	// Stage A: drains, stops, and joins Stage B (idempotent).
	void                   Stop();

	[[nodiscard]] uint64_t Head() const noexcept { return m_head; }
	[[nodiscard]] bool     Reached(uint64_t position) const noexcept {
		return m_consumed.load(std::memory_order_acquire) >= position;
	}
	[[nodiscard]] bool Idle() const noexcept {
		return m_consumed.load(std::memory_order_acquire) == m_head;
	}

	// Stage A (or after Drain): returns cumulative statistics.
	[[nodiscard]] StatsSnapshot GetStats() const noexcept;
	// Stage A (after Drain, e.g. SuspendPoint): prints per-window PERF_DIAG summary.
	void                        Print(std::FILE* out, double seconds, uint64_t frames);

private:
	struct Header {
		uint32_t size;    // 64B-aligned distance to next slot; 0 = wrap to ring start.
		uint32_t payload; // Valid payload bytes written by Stage A.
	};
	static_assert(sizeof(Header) == 8);

	struct alignas(64) RingBlock {
		uint8_t bytes[64];
	};
	static_assert(sizeof(RingBlock) == 64 && alignof(RingBlock) == 64);

	[[nodiscard]] uint8_t*       RingData() noexcept { return m_ring[0].bytes; }
	[[nodiscard]] const uint8_t* RingData() const noexcept { return m_ring[0].bytes; }

	static constexpr uint32_t Align64(uint32_t size) noexcept {
		return (size + 63u) & ~63u;
	}

	void WaitForSpace(uint64_t at, uint64_t size);
	void Run(const std::stop_token& stop);

	static thread_local bool s_on_stage_b;

	Handler                     m_handler;
	void*                       m_context;
	ThreadHook                  m_on_start;
	ThreadHook                  m_on_stop;
	uint64_t                    m_capacity;
	uint64_t                    m_mask;
	std::unique_ptr<RingBlock[]> m_ring;
	std::chrono::microseconds   m_spin_time;

	// Stage A only.
	uint64_t                       m_head         = 0;
	uint32_t                       m_pending_size = 0;
	uint64_t                       m_packets      = 0;
	uint64_t                       m_drains       = 0;
	uint64_t                       m_drain_ns     = 0;
	uint64_t                       m_space_wait_ns = 0;
	std::array<uint64_t, NumReasons> m_drains_by_reason {};
	std::array<uint64_t, NumReasons> m_drain_ns_by_reason {};

	// Print window baselines (Stage A).
	uint64_t m_last_packets       = 0;
	uint64_t m_last_drains        = 0;
	uint64_t m_last_drain_ns      = 0;
	uint64_t m_last_space_wait_ns = 0;
	uint64_t m_last_busy_ns       = 0;

	alignas(64) std::atomic<uint64_t> m_published {0};
	alignas(64) std::atomic<uint64_t> m_consumed {0};
	alignas(64) std::atomic<uint32_t> m_wake {0};
	std::atomic<bool>                 m_sleeping {false};
	alignas(64) std::atomic<uint64_t> m_busy_ns {0};
	std::jthread                      m_thread;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPIPE_H_
