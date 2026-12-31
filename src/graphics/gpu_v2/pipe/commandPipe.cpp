#include "graphics/gpu_v2/pipe/commandPipe.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstring>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Kyty::GpuV2 {

namespace {

constexpr uint64_t MIN_CAPACITY = 4096;
constexpr uint64_t MAX_CAPACITY = 1ull << 30;
constexpr uint32_t MAX_SPIN_US  = 10000;
constexpr uint64_t NO_TARGET    = UINT64_MAX;

// Of a waiting producer before it sleeps: tens of microseconds, as most waits are short.
constexpr uint32_t PRODUCER_SPINS = 4096;

thread_local const CommandPipe* t_consumed_pipe = nullptr;

void Pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

uint64_t NowNs() noexcept {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

// Each counter has one writer, so this needs no locked instruction.
void Add(std::atomic<uint64_t>& counter, uint64_t value) noexcept {
	counter.store(counter.load(std::memory_order_relaxed) + value, std::memory_order_relaxed);
}

constexpr uint64_t SlotSize(uint32_t packet_size) noexcept {
	return (static_cast<uint64_t>(packet_size) + 63u) & ~uint64_t {63};
}

} // namespace

const char* DrainReasonName(uint32_t reason) noexcept {
	switch (reason) {
		case DrainGuestRequest: return "guest_request";
		case DrainQueueSwitch: return "queue_switch";
		case DrainSubmissionEnd: return "submission_end";
		case DrainIndirectDraw: return "indirect_draw";
		case DrainIndirectDispatch: return "indirect_dispatch";
		case DrainReadback: return "readback";
		case DrainShutdown: return "shutdown";
		case DrainOther: return "other";
		default: return nullptr;
	}
}

CommandPipe::CommandPipe(const PipeConfig& config)
    : m_capacity(std::bit_ceil(std::clamp(config.capacity_bytes, MIN_CAPACITY, MAX_CAPACITY))),
      m_spin_us(std::min(config.spin_us, MAX_SPIN_US)), m_enable_stats(config.enable_stats),
      m_ring(std::make_unique_for_overwrite<RingBlock[]>(m_capacity / sizeof(RingBlock))) {}

CommandPipe::~CommandPipe() {
	Stop();
}

bool CommandPipe::Start(Consumer consumer) {
	if (m_thread.joinable() || !consumer) {
		return false;
	}
	m_consumer = std::move(consumer);
	m_thread   = std::jthread([this](const std::stop_token& stop) { Run(stop); });
	return true;
}

void CommandPipe::Stop() {
	assert(!OnConsumerThread());
	if (!m_thread.joinable() || OnConsumerThread()) {
		return;
	}
	Drain(DrainShutdown);
	m_thread.request_stop();
	m_wake.fetch_add(1, std::memory_order_seq_cst);
	m_wake.notify_one();
	m_thread.join();
	m_consumer = nullptr;
}

bool CommandPipe::OnConsumerThread() const noexcept {
	return t_consumed_pipe == this;
}

uint32_t CommandPipe::MaxPayloadBytes() const noexcept {
	return static_cast<uint32_t>(m_capacity / 4u - sizeof(PacketHeader));
}

bool CommandPipe::Accepts(uint32_t payload_bytes) const noexcept {
	return payload_bytes <= MaxPayloadBytes() && !OnConsumerThread() && m_thread.joinable();
}

bool CommandPipe::Push(PacketKind kind, const void* payload, uint32_t payload_bytes,
                       uint16_t flags) {
	if (!Accepts(payload_bytes) || (payload == nullptr && payload_bytes != 0)) [[unlikely]] {
		return false;
	}
	const auto     size   = static_cast<uint32_t>(sizeof(PacketHeader)) + payload_bytes;
	const uint64_t slot   = SlotSize(size);
	const uint64_t offset = m_head & (m_capacity - 1);
	// A packet is never split. A tail too short for it is skipped, which a size of 0 tells the consumer.
	const uint64_t skipped = offset + slot > m_capacity ? m_capacity - offset : 0;
	const uint64_t at      = m_head + skipped;
	const uint64_t end     = at + slot;

	if (end > m_capacity && m_consumed.load(std::memory_order_acquire) < end - m_capacity)
	    [[unlikely]] {
		const uint64_t start = m_enable_stats ? NowNs() : 0;
		WaitConsumed(end - m_capacity);
		Add(m_space_waits, 1);
		Add(m_space_wait_ns, m_enable_stats ? NowNs() - start : 0);
	}

	if (skipped != 0) [[unlikely]] {
		const PacketHeader wrap {};
		std::memcpy(At(m_head), &wrap, sizeof(wrap));
	}
	const PacketHeader header {size, kind, flags, m_enable_stats ? NowNs() : 0};
	std::memcpy(At(at), &header, sizeof(header));
	if (payload_bytes != 0) {
		std::memcpy(At(at) + sizeof(header), payload, payload_bytes);
	}

	m_head = end;
	Add(m_packets, 1);
	// Pairs with Run(): either this sees the sleeper, or the sleeper sees the new position.
	m_published.store(end, std::memory_order_seq_cst);
	if (m_sleeping.load(std::memory_order_seq_cst)) [[unlikely]] {
		m_wake.fetch_add(1, std::memory_order_seq_cst);
		m_wake.notify_one();
	}
	return true;
}

void CommandPipe::Drain(uint32_t reason) {
	assert(!OnConsumerThread());
	if (OnConsumerThread() || m_consumed.load(std::memory_order_acquire) == m_head) {
		return;
	}
	const uint32_t slot  = reason < NUM_DRAIN_REASONS ? reason : static_cast<uint32_t>(DrainOther);
	const uint64_t start = m_enable_stats ? NowNs() : 0;
	WaitConsumed(m_head);
	const uint64_t waited = m_enable_stats ? NowNs() - start : 0;
	Add(m_drains, 1);
	Add(m_drain_ns, waited);
	Add(m_drains_by_reason[slot], 1);
	Add(m_drain_ns_by_reason[slot], waited);
}

// Spins for a short wait and sleeps for a long one.
void CommandPipe::WaitConsumed(uint64_t target) {
	for (uint32_t spins = 0; spins < PRODUCER_SPINS; ++spins) {
		if (m_consumed.load(std::memory_order_acquire) >= target) {
			return;
		}
		Pause();
	}
	// Pairs with Run(): either the consumer sees the target, or this sees its new position.
	m_wait_target.store(target, std::memory_order_seq_cst);
	for (uint64_t seen = m_consumed.load(std::memory_order_seq_cst); seen < target;
	     seen          = m_consumed.load(std::memory_order_seq_cst)) {
		m_consumed.wait(seen, std::memory_order_seq_cst);
	}
	m_wait_target.store(NO_TARGET, std::memory_order_relaxed);
}

void CommandPipe::Run(const std::stop_token& stop) {
	t_consumed_pipe     = this;
	const auto spin     = std::chrono::microseconds(m_spin_us);
	uint64_t   at       = m_consumed.load(std::memory_order_relaxed);
	const auto consumed = [this](uint64_t position) {
		m_consumed.store(position, std::memory_order_seq_cst);
		if (position >= m_wait_target.load(std::memory_order_seq_cst)) [[unlikely]] {
			m_consumed.notify_one();
		}
	};

	for (;;) {
		if (m_published.load(std::memory_order_acquire) == at) {
			const auto spin_until = std::chrono::steady_clock::now() + spin;
			for (uint32_t spins = 1; m_published.load(std::memory_order_acquire) == at; ++spins) {
				if (stop.stop_requested()) {
					t_consumed_pipe = nullptr;
					return;
				}
				Pause();
				if ((spins & 255u) == 0u && std::chrono::steady_clock::now() >= spin_until) {
					const uint32_t seen = m_wake.load(std::memory_order_seq_cst);
					m_sleeping.store(true, std::memory_order_seq_cst);
					if (m_published.load(std::memory_order_seq_cst) == at && !stop.stop_requested()) {
						Add(m_consumer_sleeps, 1);
						m_wake.wait(seen, std::memory_order_seq_cst);
					}
					m_sleeping.store(false, std::memory_order_relaxed);
				}
			}
		}

		const auto* header = reinterpret_cast<const PacketHeader*>(At(at));
		if (header->size == 0) [[unlikely]] {
			// Published together with the packet behind it.
			at += m_capacity - (at & (m_capacity - 1));
			header = reinterpret_cast<const PacketHeader*>(At(at));
		}
		const uint64_t next  = at + SlotSize(header->size);
		const uint64_t start = m_enable_stats ? NowNs() : 0;
		const uint64_t sent  = header->submit_time_ns;
		m_consumer(header, header + 1);
		if (m_enable_stats) {
			Add(m_busy_ns, NowNs() - start);
			Add(m_handover_ns, start > sent ? start - sent : 0);
		}
		Add(m_consumed_packets, 1);
		at = next;
		consumed(at);
	}
}

PipeStats CommandPipe::GetStats() const {
	const auto get = [](const Counter& counter) { return counter.load(std::memory_order_relaxed); };
	PipeStats  stats;
	stats.packets          = get(m_packets);
	stats.consumed_packets = get(m_consumed_packets);
	stats.drains           = get(m_drains);
	stats.drain_ns         = get(m_drain_ns);
	stats.space_waits      = get(m_space_waits);
	stats.space_wait_ns    = get(m_space_wait_ns);
	stats.consumer_sleeps  = get(m_consumer_sleeps);
	stats.consumer_busy_ns = get(m_busy_ns);
	stats.handover_ns      = get(m_handover_ns);
	for (uint32_t reason = 0; reason < NUM_DRAIN_REASONS; ++reason) {
		stats.drains_by_reason[reason]   = get(m_drains_by_reason[reason]);
		stats.drain_ns_by_reason[reason] = get(m_drain_ns_by_reason[reason]);
	}
	return stats;
}

} // namespace Kyty::GpuV2
