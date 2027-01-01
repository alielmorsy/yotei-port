#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYNOTES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYNOTES_H_

#include "common/longFrames.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics {

// KYTY_EARLY_LOOK=1: the draw threads look at draws and dispatches while the game still records the list they are in,
// see EarlyLook, and what they read serves the submitted list if it still holds. 2 also compares what they saw with what
// is there at the turn of each, and reads all that is handed over once more. 3 takes turns of 20 s with 1 and 0 (see
// Turns). Off by default. Not constant for the tests.
inline int g_early_look = [] {
	const char* value = std::getenv("KYTY_EARLY_LOOK");
	return value == nullptr ? 0 : std::atoi(value);
}();

// What the library notes of each draw and dispatch the game records. Any thread of the game adds, without a lock: each
// has a ring of its own, and what finds it full is lost. One thread at a time takes.
namespace EarlyNotes {

// Whether it works now.
inline std::atomic<bool> g_on {g_early_look != 0};

enum class Kind : uint32_t {
	Draw,
	Dispatch,
	AllDone, // The game is through with all lists it will submit next. No packet.
};

struct Note {
	const uint32_t* packet = nullptr; // Of the draw itself, behind the library's tag if it has one.
	const uint32_t* bottom = nullptr; // Where the memory begins that the list writes to at present.
	const void*     list   = nullptr; // The game's object. It may use it again for another list.
	uint64_t        ticks  = 0;
	uint32_t        size_dw = 0;
	Kind            kind    = Kind::Draw;
};

struct Ring {
	static constexpr uint32_t Size = 4096; // A power of two.

	alignas(64) std::atomic<uint32_t> head {0};
	uint32_t                          seen_tail = 0; // The adding thread's.
	std::atomic<uint64_t>             dropped {0};
	alignas(64) std::atomic<uint32_t> tail {0};
	Ring*                             next = nullptr;
	std::array<Note, Size>            notes {};
};

// So many notes of a thread are worth waking somebody, which costs the game's thread some us.
inline constexpr uint32_t Batch = 32;

// Never freed, as the game's threads may add until the process ends. There are some twenty.
inline std::atomic<Ring*>     g_rings {nullptr};
inline thread_local Ring*     t_ring = nullptr;
// What the draw threads sleep on, here as the game's threads wake them without knowing whether they are still there.
alignas(64) inline std::atomic<uint32_t> g_wake {0};
inline std::atomic<uint32_t>             g_sleeping {0};
inline std::atomic<uint32_t>             g_all_done {0}; // Notes of that kind so far.

[[gnu::noinline]] inline Ring* MakeRing() {
	auto* ring = new Ring;
	ring->next = g_rings.load(std::memory_order_relaxed);
	while (!g_rings.compare_exchange_weak(ring->next, ring, std::memory_order_release, std::memory_order_relaxed)) {
	}
	return t_ring = ring;
}

[[gnu::noinline]] inline void Wake() {
	g_wake.fetch_add(1);
	g_wake.notify_one();
}

inline void Add(Kind kind, const void* list, const uint32_t* bottom, const uint32_t* packet, uint32_t size_dw) {
	if (!g_on.load(std::memory_order_relaxed)) [[likely]] {
		return;
	}
	auto* ring = t_ring;
	if (ring == nullptr) [[unlikely]] {
		ring = MakeRing();
	}
	const auto head = ring->head.load(std::memory_order_relaxed);
	if (head - ring->seen_tail == Ring::Size) [[unlikely]] {
		ring->seen_tail = ring->tail.load(std::memory_order_acquire);
		if (head - ring->seen_tail == Ring::Size) {
			ring->dropped.fetch_add(1, std::memory_order_relaxed);
			return;
		}
	}
	ring->notes[head % Ring::Size] = {packet, bottom, list, Common::LongFrames::Detail::Ticks(), size_dw, kind};
	ring->head.store(head + 1u, std::memory_order_release);
	if (kind == Kind::AllDone) [[unlikely]] {
		g_all_done.fetch_add(1, std::memory_order_release);
	}
	// Somebody who falls asleep this very moment can be missed. The next batch finds him.
	if (((head + 1u) % Batch == 0 || kind == Kind::AllDone) && g_sleeping.load(std::memory_order_relaxed) != 0)
	    [[unlikely]] {
		Wake();
	}
}

} // namespace EarlyNotes

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYNOTES_H_
