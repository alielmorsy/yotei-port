#include "graphics/host_gpu/renderer/drawPipe.h"

#include "common/assert.h"
#include "common/config.h"
#include "common/emulatorConfig.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

void Pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

uint64_t NsSince(std::chrono::steady_clock::time_point start) noexcept {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
	        .count());
}

std::chrono::microseconds ReadSpinTime() noexcept {
	if (const char* env = std::getenv("KYTY_DRAW_PIPE_SPIN_US"); env != nullptr && env[0] != '\0') {
		return std::chrono::microseconds(std::clamp(std::atol(env), 0l, 10000l));
	}
	const auto hw = std::thread::hardware_concurrency();
	return std::chrono::microseconds(hw >= 12u ? 150 : 50);
}

const char* ReasonName(uint32_t reason) noexcept {
	switch (reason) {
		case DrawPipe::ReasonGuestRequest: return "guest_req";
		case DrawPipe::ReasonQueueSwitch: return "queue_switch";
		case DrawPipe::ReasonSubmissionEnd: return "sub_end";
		case DrawPipe::ReasonIndirectDraw: return "indirect_draw";
		case DrawPipe::ReasonIndirectDispatch: return "indirect_disp";
		case DrawPipe::ReasonShutdown: return "shutdown";
		case DrawPipe::ReasonOther: return "other";
		default: return nullptr;
	}
}

} // namespace

thread_local bool DrawPipe::s_on_stage_b = false;

bool DrawPipe::Wanted() noexcept {
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	return Config::GetGpuBackendConfig().draw_pipe;
#else
	static const bool wanted = [] {
		const char* env = std::getenv("KYTY_DRAW_PIPE");
		return env != nullptr && env[0] == '1';
	}();
	return wanted;
#endif
}

bool DrawPipe::PipelinedDispatchesWanted() noexcept {
	static const bool wanted = [] {
		const char* env = std::getenv("KYTY_DRAW_PIPE_DISPATCH");
		return env == nullptr || env[0] != '0';
	}();
	return wanted;
}

bool DrawPipe::OnStageB() noexcept {
	return s_on_stage_b;
}

DrawPipe::DrawPipe(Handler handler, void* context, ThreadHook on_start, ThreadHook on_stop,
                   uint64_t capacity)
    : m_handler(handler), m_context(context), m_on_start(on_start), m_on_stop(on_stop),
      m_capacity(capacity), m_mask(capacity - 1u), m_spin_time(ReadSpinTime()) {
	EXIT_IF(m_handler == nullptr);
	EXIT_IF(m_capacity < 4096u || (m_capacity & m_mask) != 0);
	m_ring   = std::make_unique<RingBlock[]>(m_capacity / sizeof(RingBlock));
	m_thread = std::jthread([this](const std::stop_token& stop) { Run(stop); });
}

DrawPipe::~DrawPipe() {
	Stop();
}

void DrawPipe::Stop() {
	if (!m_thread.joinable()) {
		return;
	}
	Drain(ReasonShutdown);
	m_thread.request_stop();
	m_published.fetch_add(0, std::memory_order_seq_cst);
	m_wake.fetch_add(1, std::memory_order_seq_cst);
	m_wake.notify_one();
	m_thread.join();
}

void DrawPipe::WaitForSpace(uint64_t at, uint64_t size) {
	if (at + size - m_consumed.load(std::memory_order_acquire) <= m_capacity) [[likely]] {
		return;
	}
	const auto start = std::chrono::steady_clock::now();
	for (uint32_t spins = 0; at + size - m_consumed.load(std::memory_order_acquire) > m_capacity;
	     ++spins) {
		if (spins < 4096u) {
			Pause();
		} else {
			std::this_thread::yield();
		}
	}
	m_space_wait_ns += NsSince(start);
}

uint8_t* DrawPipe::Begin(uint32_t payload_size) {
	const uint32_t slot_size = Align64(payload_size + static_cast<uint32_t>(sizeof(Header)));
	EXIT_IF(slot_size > m_capacity / 4u);
	uint64_t       at     = m_head;
	const uint64_t offset = at & m_mask;
	if (offset + slot_size > m_capacity) {
		// Wrap: emit a zero-size marker covering the tail of the ring.
		const uint64_t tail = m_capacity - offset;
		WaitForSpace(at, tail);
		auto* wrap    = reinterpret_cast<Header*>(RingData() + offset);
		wrap->size    = 0;
		wrap->payload = 0;
		at += tail;
		m_head = at;
		m_published.store(at, std::memory_order_release);
	}
	WaitForSpace(at, slot_size);
	m_pending_size = slot_size;
	auto* header   = reinterpret_cast<Header*>(RingData() + (at & m_mask));
	header->size   = slot_size;
	return reinterpret_cast<uint8_t*>(header + 1);
}

void DrawPipe::Commit(uint32_t payload_size) {
	auto* header    = reinterpret_cast<Header*>(RingData() + (m_head & m_mask));
	header->payload = payload_size;
	m_head += m_pending_size;
	m_published.store(m_head, std::memory_order_seq_cst);
	++m_packets;
	if (m_sleeping.load(std::memory_order_seq_cst)) [[unlikely]] {
		m_wake.fetch_add(1, std::memory_order_seq_cst);
		m_wake.notify_one();
	}
}

void DrawPipe::Drain(uint32_t reason) {
	if (m_consumed.load(std::memory_order_acquire) == m_head) [[likely]] {
		return;
	}
	++m_drains;
	const uint32_t slot = reason < NumReasons ? reason : static_cast<uint32_t>(ReasonOther);
	++m_drains_by_reason[slot];
	const auto start = std::chrono::steady_clock::now();
	for (uint32_t spins = 0; m_consumed.load(std::memory_order_acquire) != m_head; ++spins) {
		if (spins < 4096u) {
			Pause();
		} else {
			std::this_thread::yield();
		}
	}
	const uint64_t waited = NsSince(start);
	m_drain_ns += waited;
	m_drain_ns_by_reason[slot] += waited;
}

DrawPipe::StatsSnapshot DrawPipe::GetStats() const noexcept {
	return {
	    .packets         = m_packets,
	    .drains          = m_drains,
	    .drain_ns        = m_drain_ns,
	    .space_wait_ns   = m_space_wait_ns,
	    .stage_b_busy_ns = m_busy_ns.load(std::memory_order_relaxed),
	};
}

void DrawPipe::Print(std::FILE* out, double seconds, uint64_t frames) {
	const double   denom      = static_cast<double>(std::max<uint64_t>(frames, 1u));
	const uint64_t packets    = m_packets - std::exchange(m_last_packets, m_packets);
	const uint64_t drains     = m_drains - std::exchange(m_last_drains, m_drains);
	const uint64_t drain_ns   = m_drain_ns - std::exchange(m_last_drain_ns, m_drain_ns);
	const uint64_t space_ns   = m_space_wait_ns - std::exchange(m_last_space_wait_ns, m_space_wait_ns);
	const uint64_t busy_total = m_busy_ns.load(std::memory_order_relaxed);
	const uint64_t busy_ns    = busy_total - std::exchange(m_last_busy_ns, busy_total);

	std::fprintf(out,
	             "  DRAW_PIPE per frame (%.2fs): packets=%.1f drains=%.1f | stageA wait=%.3f ms "
	             "(ring=%.3f ms) | stageB busy=%.3f ms\n",
	             seconds, static_cast<double>(packets) / denom, static_cast<double>(drains) / denom,
	             static_cast<double>(drain_ns) / 1e6 / denom,
	             static_cast<double>(space_ns) / 1e6 / denom,
	             static_cast<double>(busy_ns) / 1e6 / denom);

	std::vector<std::pair<uint64_t, uint32_t>> top;
	for (uint32_t r = 0; r < NumReasons; ++r) {
		if (m_drains_by_reason[r] != 0) {
			top.emplace_back(m_drain_ns_by_reason[r], r);
		}
	}
	if (!top.empty()) {
		std::ranges::sort(top, std::greater {});
		top.resize(std::min<size_t>(top.size(), 8u));
		std::fprintf(out, "    top drains/f:");
		for (const auto& [ns, r]: top) {
			const double cnt = static_cast<double>(m_drains_by_reason[r]) / denom;
			const double ms  = static_cast<double>(ns) / 1e6 / denom;
			if (const char* name = ReasonName(r); name != nullptr) {
				std::fprintf(out, " %s=%.1f(%.3fms)", name, cnt, ms);
			} else {
				std::fprintf(out, " op0x%02x=%.1f(%.3fms)", r, cnt, ms);
			}
		}
		std::fprintf(out, "\n");
	}
	m_drains_by_reason   = {};
	m_drain_ns_by_reason = {};
}

void DrawPipe::Run(const std::stop_token& stop) {
	s_on_stage_b = true;
	if (m_on_start != nullptr) {
		m_on_start(m_context);
	}
	uint64_t at = 0;
	for (;;) {
		uint64_t available = m_published.load(std::memory_order_acquire);
		if (available == at) {
			const auto spin_until = std::chrono::steady_clock::now() + m_spin_time;
			for (uint32_t spins = 1; available == at; ++spins) {
				if (stop.stop_requested()) {
					if (m_on_stop != nullptr) {
						m_on_stop(m_context);
					}
					s_on_stage_b = false;
					return;
				}
				Pause();
				if ((spins & 255u) == 0u && std::chrono::steady_clock::now() >= spin_until) {
					const uint32_t seen = m_wake.load(std::memory_order_seq_cst);
					m_sleeping.store(true, std::memory_order_seq_cst);
					if (m_published.load(std::memory_order_seq_cst) == at &&
					    !stop.stop_requested()) {
						m_wake.wait(seen, std::memory_order_seq_cst);
					}
					m_sleeping.store(false, std::memory_order_relaxed);
				}
				available = m_published.load(std::memory_order_acquire);
			}
		}
		const auto* header = reinterpret_cast<const Header*>(RingData() + (at & m_mask));
		if (header->size == 0) {
			at += m_capacity - (at & m_mask);
			m_consumed.store(at, std::memory_order_release);
			continue;
		}
		const auto start = std::chrono::steady_clock::now();
		m_handler(m_context, reinterpret_cast<const uint8_t*>(header + 1), header->payload);
		m_busy_ns.fetch_add(NsSince(start), std::memory_order_relaxed);
		at += header->size;
		m_consumed.store(at, std::memory_order_release);
	}
}

} // namespace Libs::Graphics
