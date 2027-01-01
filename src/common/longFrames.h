#ifndef KYTY_COMMON_LONG_FRAMES_H_
#define KYTY_COMMON_LONG_FRAMES_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#else
#include <chrono>
#endif

// One line for every long frame about where its time went, always on. A few threads note what they wait
// for; the present thread compares the sums at every flip. Nobody takes a lock for it.
namespace Common::LongFrames {

enum class Who : uint8_t {
	Gpu,
	Recorder,
	Game, // The thread that ends the game's frames, see GuestGpu::SuspendPoint.
	Present,
	Completion,
	MemoryMap,
	Files,
	Store,
	Profile,
	Free,
	Count
};

// What a thread waits for, or a job of its own. Of nested ones the outermost counts.
enum class Part : uint8_t {
	NoList,
	Labels, // Every list is stopped at one.
	Card,
	Readback,
	Ring, // Memory for uploads that the card still reads.
	GpuThread,
	Recorder,
	DrawThreads,
	Compile,
	Load,
	Submit,
	Protect,
	PageLock,
	TrackerLock, // Only with statistics, see TrackingSpinLock.
	VideoMemory,
	VideoMemoryFull, // The second try, after everything that was to be freed.
	SparseBind,
	Eviction,
	Unmap,
	Prefetch,
	Files,
	FlipSlot,
	Paused,
	Acquire,
	Present,
	Look,
	Trim,
	Save,
	Profile,
	Free,
	WriteFault,
	// The rest of the frame, of threads whose time on a core is known.
	Ran,
	Unknown,
	Count
};

constexpr size_t WhoCount  = static_cast<size_t>(Who::Count);
constexpr size_t PartCount = static_cast<size_t>(Part::Count);
constexpr size_t WaitCount = static_cast<size_t>(Part::Ran);

// What is made, loaded or freed, noted only with the performance log.
enum class Thing : uint8_t {
	ImageLoaded,
	ImageMade,
	ImageFreed,
	BufferMade,
	LogPage, // Of the performance log itself.
	Count
};
constexpr size_t ThingCount = static_cast<size_t>(Thing::Count);
struct Amount {
	uint64_t pieces = 0;
	uint64_t bytes  = 0;
};

struct Cause {
	Who  who  = Who::Gpu;
	Part part = Part::NoList;
};

struct Frame {
	double at_s = 0; // Since the start.
	double ms   = 0;
	// Milliseconds. Attribute() fills in Ran and Unknown of the GPU thread and the game's.
	std::array<std::array<float, PartCount>, WhoCount> parts {};
	// On a core outside of the parts; 0 if the host does not tell.
	std::array<float, WhoCount> ran {};
	float    paused_ms       = 0; // The game, for compiles.
	float    submission_ms   = 0; // The longest wait for one of the card's submissions.
	uint64_t upload_bytes    = 0;
	uint64_t file_bytes      = 0;
	uint64_t page_faults     = 0;
	// Pieces of memory for the card that Windows gave and took back.
	uint64_t allocated       = 0;
	uint64_t allocated_bytes = 0;
	uint64_t freed           = 0;
	uint64_t freed_bytes     = 0;
	std::array<Amount, ThingCount> things {};
	bool     card_over_budget = false;
	Cause    cause;

	[[nodiscard]] float Of(Who who, Part part) const {
		return parts[static_cast<size_t>(who)][static_cast<size_t>(part)];
	}
	[[nodiscard]] float& Of(Who who, Part part) {
		return parts[static_cast<size_t>(who)][static_cast<size_t>(part)];
	}
};

[[nodiscard]] bool        IsLong(double ms, double average_ms);
void                      Attribute(Frame& frame);
[[nodiscard]] std::string Describe(const Frame& frame);

// The parts of one thread over some frames.
class PartSums {
public:
	void                      Add(const Frame& frame, Who who);
	[[nodiscard]] double      Average(Part part) const;
	[[nodiscard]] uint32_t    Frames() const noexcept { return m_frames; }
	[[nodiscard]] std::string Text() const; // In ms per frame, the largest first.

private:
	std::array<double, PartCount> m_parts {};
	double                        m_ms     = 0;
	uint32_t                      m_frames = 0;
};

// How even the time from one event to the next is.
class Intervals {
public:
	void                      Add(double ms) { m_ms.push_back(ms); }
	[[nodiscard]] double      Median() const;
	[[nodiscard]] double      MeanChange() const;
	[[nodiscard]] std::string Text() const;

private:
	std::vector<double> m_ms; // In order.
};

// Per-frame breakdown of the game's frame thread, for FRAME_ALT when intervals alternate.
struct GameFrame {
	double   frame_ms        = 0;
	double   rb_ms           = 0;
	double   suspend_wait_ms = 0;
	double   flip_wait_ms    = 0;
	uint64_t top_rb_addr     = 0; // 64 KiB guest block of the longest readback wait, or 0.
	uint64_t top_rb_writer   = 0; // Shader hash that wrote it, or 0 if unknown.
};

// The frames of one page of the performance log.
class FramePage {
public:
	static constexpr size_t MaxSlow = 5;
	static constexpr size_t MaxFrames = 1024; // If no page is taken.

	void Add(const Frame& frame) {
		if (m_frames.size() < MaxFrames) m_frames.push_back(frame);
	}
	// A line for each of the longest frames over 1.5 times the median, in order, against the mean of the others.
	[[nodiscard]] std::string Text() const;

private:
	std::vector<Frame> m_frames;
};

class Summary {
public:
	static constexpr uint32_t MaxLines = 200;

	// Whether the frame gets a line of its own.
	bool                      Add(const Frame& frame);
	// Every frame, for the share of those with video memory allocated or freed.
	void                      Count(bool is_long, bool memory);
	[[nodiscard]] std::string Text() const;

private:
	struct Sum {
		uint32_t frames = 0;
		double   ms     = 0;
	};
	struct Longest {
		double at_s = 0;
		double ms   = 0;
		Cause  cause;
	};
	std::array<std::array<Sum, PartCount>, WhoCount> m_causes {};
	std::array<Longest, 10>                          m_longest {};
	Sum                                              m_all;
	struct Share {
		uint64_t frames = 0;
		uint64_t memory = 0;
	};
	std::array<Share, 2> m_shares {}; // Of the ordinary frames and of the long ones.
};

template <bool Runs>
class BasicScope;

namespace Detail {

constexpr uint32_t PartBits = 5;
static_assert(WaitCount <= 1u << PartBits);

// Written by its thread, read by the present thread. In ticks.
struct alignas(64) Track {
	std::atomic<uint64_t>                        current {0}; // The start << PartBits | part, or 0.
	std::array<std::atomic<uint64_t>, WaitCount> done {};
	std::atomic<uint64_t>                        ran_inside {0}; // On a core in RunningScopes.
	std::atomic<uint64_t>                        longest {0};    // Since the last flip.
	std::atomic<void*>                           thread {nullptr};
	std::atomic<uint32_t>                        thread_id {0};
};

inline std::array<Track, WhoCount> g_tracks;
inline thread_local Track*         t_track = nullptr;
inline thread_local BasicScope<false>* t_scope = nullptr;
inline std::atomic<uint64_t>       g_upload_bytes {0};
inline std::atomic<uint64_t>       g_file_bytes {0};
inline std::atomic<bool>           g_card_over_budget {false};
struct Memory {
	std::atomic<uint64_t> pieces {0};
	std::atomic<uint64_t> bytes {0};
};
inline Memory                      g_allocated, g_freed;
inline std::array<Memory, ThingCount> g_things;

inline uint64_t Ticks() noexcept {
#if defined(_M_X64) || defined(__x86_64__)
	return __rdtsc();
#else
	return static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

// Ticks the calling thread was on a core.
[[nodiscard]] uint64_t OwnCycles() noexcept;

} // namespace Detail

// The calling thread is this one from now on. Does nothing if it already is another.
void Watch(Who who) noexcept;
[[nodiscard]] inline bool IsThread(Who who) noexcept {
	return Detail::t_track == &Detail::g_tracks[static_cast<size_t>(who)];
}
[[nodiscard]] inline bool IsWatched(Who who) noexcept {
	return Detail::t_track == &Detail::g_tracks[static_cast<size_t>(who)];
}

// Its lifetime counts for `part` if the thread is watched. Runs: a part in which the thread mostly runs
// or spins, so that this time on a core is not taken for the rest of the frame's. Costs two system calls.
template <bool Runs>
class BasicScope final {
public:
	explicit BasicScope(Part part) noexcept {
		auto* track = Detail::t_track;
		if (track == nullptr || track->current.load(std::memory_order_relaxed) != 0) {
			return;
		}
		m_track = track;
		m_part  = part;
		if constexpr (Runs) {
			m_cycles = Detail::OwnCycles();
		}
		m_start = Detail::Ticks();
		track->current.store(m_start << Detail::PartBits | static_cast<uint64_t>(part),
		                     std::memory_order_relaxed);
		if constexpr (!Runs) {
			Detail::t_scope = this;
		}
	}
	~BasicScope() {
		if (m_track == nullptr) {
			return;
		}
		if constexpr (!Runs) {
			if (Detail::t_scope == this) {
				Detail::t_scope = nullptr;
			}
		}
		const auto ticks = Detail::Ticks() - m_start;
		// First, so that a flip in between misses the part rather than counting it twice.
		m_track->current.store(0, std::memory_order_relaxed);
		Add(m_track->done[static_cast<size_t>(m_part)], ticks);
		if (m_track->longest.load(std::memory_order_relaxed) < ticks) {
			m_track->longest.store(ticks, std::memory_order_relaxed);
		}
		if constexpr (Runs) {
			Add(m_track->ran_inside, Detail::OwnCycles() - m_cycles);
		}
	}
	BasicScope(const BasicScope&)            = delete;
	BasicScope& operator=(const BasicScope&) = delete;

private:
	friend class PausePart;

	// Only this thread writes it.
	static void Add(std::atomic<uint64_t>& sum, uint64_t ticks) noexcept {
		sum.store(sum.load(std::memory_order_relaxed) + ticks, std::memory_order_release);
	}

	Detail::Track* m_track = nullptr;
	Part           m_part {};
	uint64_t       m_start  = 0;
	uint64_t       m_cycles = 0;
};
using Scope        = BasicScope<false>;
using RunningScope = BasicScope<true>;

// Temporarily suspends an active Scope of `part` so a blocking inner Scope (such as a readback
// triggered inside a write fault) is billed to the inner part instead of `part`.
class PausePart final {
public:
	explicit PausePart(Part part) noexcept {
		auto* scope = Detail::t_scope;
		if (scope == nullptr || scope->m_part != part || scope->m_track == nullptr) {
			return;
		}
		m_saved          = scope;
		Detail::t_scope  = nullptr;
		const auto ticks = Detail::Ticks() - scope->m_start;
		scope->m_track->current.store(0, std::memory_order_relaxed);
		Scope::Add(scope->m_track->done[static_cast<size_t>(scope->m_part)], ticks);
		if (scope->m_track->longest.load(std::memory_order_relaxed) < ticks) {
			scope->m_track->longest.store(ticks, std::memory_order_relaxed);
		}
	}
	~PausePart() {
		if (m_saved == nullptr) {
			return;
		}
		m_saved->m_start = Detail::Ticks();
		m_saved->m_track->current.store(
		    m_saved->m_start << Detail::PartBits | static_cast<uint64_t>(m_saved->m_part),
		    std::memory_order_relaxed);
		Detail::t_scope = m_saved;
	}
	PausePart(const PausePart&)            = delete;
	PausePart& operator=(const PausePart&) = delete;

private:
	Scope* m_saved = nullptr;
};

// Ticks the calling thread spent in `part` so far, and 0 if it is not watched.
[[nodiscard]] inline uint64_t OwnTicks(Part part) noexcept {
	const auto* track = Detail::t_track;
	return track == nullptr ? 0 : track->done[static_cast<size_t>(part)].load(std::memory_order_relaxed);
}

inline void AddUpload(uint64_t bytes) noexcept {
	Detail::g_upload_bytes.fetch_add(bytes, std::memory_order_relaxed);
}
inline void AddFileRead(uint64_t bytes) noexcept {
	Detail::g_file_bytes.fetch_add(bytes, std::memory_order_relaxed);
}
// Any thread, for each VkDeviceMemory of the emulator. Upscalers have more of their own.
inline void AddVideoMemory(uint64_t bytes, bool freed) noexcept {
	auto& memory = freed ? Detail::g_freed : Detail::g_allocated;
	memory.pieces.fetch_add(1, std::memory_order_relaxed);
	memory.bytes.fetch_add(bytes, std::memory_order_relaxed);
}
// Any thread, with the performance log on.
inline void NoteThing(Thing thing, uint64_t bytes) noexcept {
	auto& noted = Detail::g_things[static_cast<size_t>(thing)];
	noted.pieces.fetch_add(1, std::memory_order_relaxed);
	noted.bytes.fetch_add(bytes, std::memory_order_relaxed);
}
inline void NoteCard(bool over_budget) noexcept {
	Detail::g_card_over_budget.store(over_budget, std::memory_order_relaxed);
}

// Present thread, after each frame of the game.
void OnFlip();
// The game's thread that ends the frames, each time it does.
void OnGameFrame();
// The upscaler's pass of a frame: the time that the game says its scene moved on by.
void OnScene(double ms);
// A new picture, generated ones too, was handed to Windows once the card had finished the frame.
void OnPicture();
// Of the frames since the last call, for a page of the performance log. Nothing is kept before the first call.
[[nodiscard]] std::string TakeFrameTimes();
// At shutdown.
void PrintSummary();
// Of this process on all cards, by Windows' performance counters: what really lies where. Vulkan and DXGI count what
// Windows moved out of video memory as still there. The first call opens the counters on another thread, which takes
// 0.4 s; until then, and where there are none, both are 0. Later ones take about 0.1 ms.
struct VideoMemory {
	uint64_t on_card   = 0;
	uint64_t in_system = 0;
};
[[nodiscard]] VideoMemory QueryVideoMemory();
// The same by the video memory manager of Windows, for one card, all in bytes. It also knows what was meant for video
// memory and is not there, which the counters cannot tell from what belongs in system memory.
struct MovedVideoMemory {
	uint64_t asked       = 0;     // What this process wants in video memory.
	uint64_t moved       = 0;     // Of it, what Windows took out.
	uint64_t used        = 0, budget = 0; // Of this process, as Windows counts them.
	uint64_t on_card     = 0;     // Of all processes, really there.
	bool     tells_moved = false; // Whether the card's driver lets Windows take out single blocks. Else moved stays 0.
};
// card: its LUID, as Vulkan gives it. Nothing where Windows does not answer. Not for a thread that is in a hurry.
[[nodiscard]] std::optional<MovedVideoMemory> QueryMovedVideoMemory(std::span<const uint8_t, 8> card);
// Where the time of the thread that ends the game's frames went, on average of the frames since the last call.
[[nodiscard]] std::string TakeGameParts();
// On the game's frame thread, with the performance log on: notes a readback wait or SuspendPoint wait for FRAME_ALT.
void NoteGameReadback(uint64_t address, uint64_t writer, uint64_t ns) noexcept;
void NoteSuspendWait(double ms) noexcept;
[[nodiscard]] std::string FormatFrameAlt(const std::vector<GameFrame>& frames);
[[nodiscard]] std::string FormatGameSample(double kernel_ms, double user_ms,
                                           std::span<const uint64_t> rips, bool rip_enabled);
// Once per page of the performance log, after TakeGameParts(): prints GT_SAMPLE when the game's frame thread ran
// over 25 ms/fr. When `sample_rip` is true, also samples its RIP at 1 kHz on Windows.
[[nodiscard]] std::string TakeGameSample(bool sample_rip);

} // namespace Common::LongFrames

#endif /* KYTY_COMMON_LONG_FRAMES_H_ */
