#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGESTAMPS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGESTAMPS_H_

#include <array>
#include <atomic>
#include <cstdint>

namespace Libs::Graphics {

// Of ImageStamps: all of an image in one line of the processor's cache.
struct alignas(32) ImageStampPlace {
	std::atomic<uint64_t> stamp {0}, found {0}, settled {0};
	uint64_t              touched = 0;
};

// For gpuBackend.parallelDraws: whether an image changed since another thread looked at it, in a way that a draw
// binding it could notice: layout, access, memory, contents, or that lookups may give another one. Each change has a
// number. Who takes Count before the look knows that what was found holds while At stays at or below it. Images have
// a place by their id. Two on one place only make one look changed that is not.
// Any thread changes images, as the game's stores outdate them. A change is noted after it is made, so a look that
// sees the number sees the change too.
class ImageStamps {
public:
	// More than a scene has images: two that share a place take the note that they are settled from each other.
	static constexpr uint32_t Places = 16384;
	// The layout in which a shader samples an image.
	enum class Layout : uint8_t { Color, Depth, General, Unknown };

	// Set by Start, before other threads look. Nothing is noted without it.
	static inline bool s_on = false;
	// Tests: changes get no stamp, as if a place in the code had been forgotten.
	static inline bool s_plants_missing = false;

	// When a renderer is created.
	static void Start(bool on) noexcept {
		s_on = on;
		if (on) {
			for (auto& place: s_places) {
				place.settled.store(UINT64_MAX, std::memory_order_relaxed);
				place.touched = UINT64_MAX;
			}
		}
	}
	[[nodiscard]] static uint64_t Count() noexcept { return s_count.load(std::memory_order_acquire); }
	[[nodiscard]] static uint64_t At(uint32_t image) noexcept {
		return s_places[image % Places].stamp.load(std::memory_order_acquire);
	}
	// The last change after which a lookup may give another image or view. What a state that can be settled again
	// does, as a layout, leaves it.
	[[nodiscard]] static uint64_t FoundAt(uint32_t image) noexcept {
		return s_places[image % Places].found.load(std::memory_order_acquire);
	}
	static void Change(uint32_t image, bool found) noexcept {
		t_changes++;
		t_last = image;
		if (s_plants_missing) [[unlikely]] {
			return;
		}
		const auto number = s_count.fetch_add(1u, std::memory_order_acq_rel) + 1u;
		auto&      place  = s_places[image % Places];
		if (found) Raise(place.found, number);
		Raise(place.stamp, number);
	}
	// The changes the calling thread made, also those without a stamp, and the image of the last one.
	[[nodiscard]] static uint64_t Own() noexcept { return t_changes; }
	[[nodiscard]] static uint32_t LastOwn() noexcept { return t_last; }

	// Settled: a shader can sample it as it is, in this layout. GPU thread; stamp: At from before that was looked up.
	static void NoteSettled(uint32_t image, uint64_t stamp, Layout layout) noexcept {
		s_places[image % Places].settled.store(Pack(image, stamp, layout), std::memory_order_release);
	}
	// Whether it was noted and nothing changed since.
	[[nodiscard]] static bool IsSettled(uint32_t image, Layout layout) noexcept {
		const auto& place = s_places[image % Places];
		return place.settled.load(std::memory_order_acquire) ==
		       Pack(image, place.stamp.load(std::memory_order_acquire), layout);
	}
	// That of the last time it was settled, also if it is not any more.
	[[nodiscard]] static Layout LastLayout(uint32_t image) noexcept {
		const auto settled = s_places[image % Places].settled.load(std::memory_order_acquire);
		return (settled & ImageMask) == (image & ImageMask) ? static_cast<Layout>(settled >> 24u & 3u) : Layout::Unknown;
	}
	// GPU thread: whether this is the image's first use in the frame, as far as its place tells.
	[[nodiscard]] static bool FirstUse(uint32_t image, uint64_t frame) noexcept {
		auto&      touched = s_places[image % Places].touched;
		const auto now     = frame << 32u | image;
		if (touched == now) [[likely]] {
			return false;
		}
		touched = now;
		return true;
	}

private:
	static constexpr uint64_t ImageMask = 0xffffffu;
	[[nodiscard]] static constexpr uint64_t Pack(uint32_t image, uint64_t stamp, Layout layout) noexcept {
		return stamp << 26u | static_cast<uint64_t>(layout) << 24u | (image & ImageMask);
	}
	// Two threads can come here in the other order than they got their numbers.
	static void Raise(std::atomic<uint64_t>& stamp, uint64_t number) noexcept {
		for (auto was = stamp.load(std::memory_order_relaxed);
		     was < number && !stamp.compare_exchange_weak(was, number, std::memory_order_release);) {
		}
	}

	static inline std::atomic<uint64_t>               s_count {0};
	static inline std::array<ImageStampPlace, Places> s_places {};
	static inline thread_local uint64_t               t_changes = 0;
	static inline thread_local uint32_t               t_last    = UINT32_MAX;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGESTAMPS_H_
