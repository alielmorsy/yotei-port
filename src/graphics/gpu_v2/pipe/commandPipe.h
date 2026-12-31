#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <stop_token>
#include <thread>

namespace Kyty::GpuV2 {

struct PipeConfig {
	uint64_t capacity_bytes = 16ull << 20; // Rounded up to a power of two, 4 KiB..1 GiB.
	uint32_t spin_us        = 100;         // Of an idle consumer, before it sleeps. At most 10000.
	bool     enable_stats   = true;        // Times and PacketHeader::submit_time_ns.
};

enum class PacketKind : uint16_t {
	Draw       = 1,
	Dispatch   = 2,
	Upload     = 3,
	Barrier    = 4,
	FrameBegin = 5,
	FrameEnd   = 6,
	Flush      = 7,
	Custom     = 8,
};

struct PacketHeader {
	uint32_t   size; // Of this header and the payload.
	PacketKind kind;
	uint16_t   flags;
	uint64_t   submit_time_ns; // steady_clock; 0 without stats.

	[[nodiscard]] uint32_t PayloadBytes() const {
		return size - static_cast<uint32_t>(sizeof(PacketHeader));
	}
};
static_assert(sizeof(PacketHeader) == 16);

// Why the producer drained. 0..255 are free for the caller, such as PM4 opcodes.
enum DrainReason : uint32_t {
	DrainGuestRequest = 256,
	DrainQueueSwitch,
	DrainSubmissionEnd,
	DrainIndirectDraw,
	DrainIndirectDispatch,
	DrainReadback,
	DrainShutdown,
	DrainOther, // Also every unknown number.
	NUM_DRAIN_REASONS,
};

struct PipeStats {
	uint64_t packets          = 0; // Pushed.
	uint64_t consumed_packets = 0;
	uint64_t drains           = 0; // That had to wait.
	uint64_t drain_ns         = 0;
	uint64_t space_waits      = 0;
	uint64_t space_wait_ns    = 0;
	uint64_t consumer_sleeps  = 0;
	uint64_t consumer_busy_ns = 0;
	uint64_t handover_ns      = 0; // From Push() to the consumer, summed over consumed_packets.

	std::array<uint64_t, NUM_DRAIN_REASONS> drains_by_reason {};
	std::array<uint64_t, NUM_DRAIN_REASONS> drain_ns_by_reason {};

	[[nodiscard]] double HandoverAvgUs() const {
		return consumed_packets != 0
		           ? static_cast<double>(handover_ns) / 1e3 / static_cast<double>(consumed_packets)
		           : 0.0;
	}
};

// Name of a DrainReason, or nullptr for the caller's own numbers.
[[nodiscard]] const char* DrainReasonName(uint32_t reason) noexcept;

// Lock-free ring from one producer thread (Stage A) to one consumer thread (Stage B), which runs in
// here. Push(), Drain(), Start() and Stop() belong to the producer. After Drain() the consumer is
// idle, and all it wrote is visible to the producer.
class CommandPipe final {
public:
	// The payload is 16-byte aligned and only valid during the call.
	using Consumer = std::function<void(const PacketHeader* header, const void* payload)>;

	explicit CommandPipe(const PipeConfig& config);
	~CommandPipe();
	CommandPipe(const CommandPipe&)            = delete;
	CommandPipe& operator=(const CommandPipe&) = delete;

	// False if it runs already or consumer is empty. It can start again after Stop().
	bool Start(Consumer consumer);
	// Lets the consumer finish every packet, then ends its thread. Does nothing if it is not running.
	void Stop();

	// Copies the payload. Waits while the ring is full. False, with nothing queued, if the pipe is not
	// running, the payload is above MaxPayloadBytes(), or this is the consumer's thread.
	[[nodiscard]] bool Push(PacketKind kind, const void* payload, uint32_t payload_bytes,
	                        uint16_t flags = 0);
	// Whether Push() takes a packet of this size, for what has to be done before it and cannot be undone.
	[[nodiscard]] bool Accepts(uint32_t payload_bytes) const noexcept;
	// Waits until the consumer has handled every packet. Does nothing on the consumer's thread.
	void Drain(uint32_t reason = DrainOther);

	[[nodiscard]] bool     OnConsumerThread() const noexcept;
	[[nodiscard]] uint32_t MaxPayloadBytes() const noexcept;
	[[nodiscard]] uint64_t CapacityBytes() const noexcept { return m_capacity; }

	// Since construction. From any thread.
	[[nodiscard]] PipeStats GetStats() const;

private:
	struct alignas(64) RingBlock {
		uint8_t bytes[64];
	};
	using Counter = std::atomic<uint64_t>;

	[[nodiscard]] uint8_t* At(uint64_t position) const noexcept {
		return m_ring[0].bytes + (position & (m_capacity - 1));
	}

	void WaitConsumed(uint64_t target);
	void Run(const std::stop_token& stop);

	const uint64_t               m_capacity;
	const uint32_t               m_spin_us;
	const bool                   m_enable_stats;
	std::unique_ptr<RingBlock[]> m_ring;
	Consumer                     m_consumer;

	// Written by the producer only.
	uint64_t                               m_head = 0;
	Counter                                m_packets {0};
	Counter                                m_drains {0};
	Counter                                m_drain_ns {0};
	Counter                                m_space_waits {0};
	Counter                                m_space_wait_ns {0};
	std::array<Counter, NUM_DRAIN_REASONS> m_drains_by_reason {};
	std::array<Counter, NUM_DRAIN_REASONS> m_drain_ns_by_reason {};

	alignas(64) std::atomic<uint64_t> m_published {0};
	alignas(64) std::atomic<uint64_t> m_consumed {0};
	// The position a sleeping producer waits for.
	alignas(64) std::atomic<uint64_t> m_wait_target {UINT64_MAX};
	alignas(64) std::atomic<uint32_t> m_wake {0};
	std::atomic<bool> m_sleeping {false};

	// Written by the consumer only.
	alignas(64) Counter m_consumed_packets {0};
	Counter             m_consumer_sleeps {0};
	Counter             m_busy_ns {0};
	Counter             m_handover_ns {0};

	std::jthread m_thread;
};

} // namespace Kyty::GpuV2
