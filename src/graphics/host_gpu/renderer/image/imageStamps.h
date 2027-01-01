#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGESTAMPS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGESTAMPS_H_

#include <array>
#include <atomic>
#include <cstdint>

namespace Libs::Graphics {

// For gpuBackend.parallelDraws=2: whether an image changed since another thread looked at it, in a way that a draw
// binding it could notice: layout, access, memory, contents, or that lookups may give another one. Each change has a
// number. Who takes Count before the look knows that what was found holds while At stays at or below it. Images have
// a place by their id. Two on one place only make one look changed that is not.
// Any thread changes images, as the game's stores outdate them. A change is noted after it is made, so a look that
// sees the number sees the change too.
class ImageStamps {
public:
	static constexpr uint32_t Places = 4096;

	// Set by Start, before other threads look. Nothing is noted without it.
	static inline bool s_on = false;
	// Tests: changes get no stamp, as if a place in the code had been forgotten.
	static inline bool s_plants_missing = false;

	// When a renderer is created.
	static void Start(bool on) noexcept {
		s_on = on;
		if (on) {
			for (auto& settled: s_settled) settled.store(UINT64_MAX, std::memory_order_relaxed);
		}
	}
	[[nodiscard]] static uint64_t Count() noexcept { return s_count.load(std::memory_order_acquire); }
	[[nodiscard]] static uint64_t At(uint32_t image) noexcept {
		return s_stamps[image % Places].load(std::memory_order_acquire);
	}
	static void Change(uint32_t image) noexcept {
		t_changes++;
		t_last = image;
		if (s_plants_missing) [[unlikely]] {
			return;
		}
		const auto number = s_count.fetch_add(1u, std::memory_order_acq_rel) + 1u;
		auto&      stamp  = s_stamps[image % Places];
		// Two threads can come here in the other order than they got their numbers.
		for (auto was = stamp.load(std::memory_order_relaxed);
		     was < number && !stamp.compare_exchange_weak(was, number, std::memory_order_release);) {
		}
	}
	// The changes the calling thread made, also those without a stamp, and the image of the last one.
	[[nodiscard]] static uint64_t Own() noexcept { return t_changes; }
	[[nodiscard]] static uint32_t LastOwn() noexcept { return t_last; }

	// Settled: a shader can sample it as it is. GPU thread; stamp: At from before that was looked up.
	static void NoteSettled(uint32_t image, uint64_t stamp) noexcept {
		s_settled[image % Places].store(Pack(image, stamp), std::memory_order_release);
	}
	// Whether it was noted and nothing changed since.
	[[nodiscard]] static bool IsSettled(uint32_t image) noexcept {
		return s_settled[image % Places].load(std::memory_order_acquire) == Pack(image, At(image));
	}

private:
	[[nodiscard]] static constexpr uint64_t Pack(uint32_t image, uint64_t stamp) noexcept {
		return stamp << 24u | (image & 0xffffffu);
	}

	static inline std::atomic<uint64_t>                     s_count {0};
	static inline std::array<std::atomic<uint64_t>, Places> s_stamps {};
	static inline std::array<std::atomic<uint64_t>, Places> s_settled {};
	static inline thread_local uint64_t                     t_changes = 0;
	static inline thread_local uint32_t                     t_last    = UINT32_MAX;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGESTAMPS_H_
