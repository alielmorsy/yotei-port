#ifndef KYTY_COMMON_FRAME_LATENCY_H_
#define KYTY_COMMON_FRAME_LATENCY_H_

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>

// Follows each of the game's frames from the controller read that it begins with to the present of its picture:
// for NVIDIA Reflex, which holds the game back there, and to measure how long it takes. Where neither is wanted
// every call is one test of a flag.
//
// A frame has one number. The game's frame thread gives it, the lists that it submits carry it to the GPU thread,
// and the flip carries it to the present thread, which can be one or two frames behind.
namespace Common::FrameLatency {

// Numbered as VkLatencyMarkerNV and as Streamline's markers.
enum class Mark : uint32_t {
	SimulationStart,
	SimulationEnd,
	RenderSubmitStart,
	RenderSubmitEnd,
	PresentStart,
	PresentEnd,
	InputSample
};

// What holds the game back. Note comes from any thread.
class Driver {
public:
	virtual ~Driver() = default;
	// The game's frame thread, before it reads the controller. may_wait: else it must return at once. Returns after
	// a time limit in any case, and tells whether that ended it.
	[[nodiscard]] virtual bool Begin(uint64_t frame, bool may_wait) = 0;
	virtual void               Note(Mark mark, uint64_t frame)      = 0;
};

// Of a submission to the card.
struct Tag {
	uint64_t frame = 0;
	bool     first = false;
	bool     last  = false; // It holds the flip.
};

// Which frame the submissions belong to: all up to a flip to the frame of that flip. The game sends the first lists
// of its next frame before the flip of the last one ran, and frames can only be told apart in order.
class SubmissionOrder {
public:
	// The number that the picture of a flip gets: 0 for one more flip of the same frame.
	[[nodiscard]] uint64_t Flip(uint64_t frame);
	// started: the newest frame that the game has begun.
	[[nodiscard]] Tag Next(uint64_t started);

private:
	uint64_t m_flipped = 0;
	uint64_t m_ending  = 0; // Its flip goes with the next submission.
	uint64_t m_tagged  = 0;
};

class Stats {
public:
	void                      AddPresent(double ms);
	void                      AddSleep(double ms, bool limit);
	void                      AddCard(double ms);
	[[nodiscard]] uint32_t    Frames() const noexcept { return m_frames; }
	[[nodiscard]] double      Percentile(uint32_t percent) const;
	[[nodiscard]] std::string Text() const;

private:
	std::array<uint32_t, 500> m_by_ms {}; // The last one also has all above.
	uint32_t                  m_frames   = 0;
	double                    m_ms       = 0;
	uint32_t                  m_sleeps   = 0;
	double                    m_slept_ms = 0;
	uint32_t                  m_limits   = 0;
	uint32_t                  m_cards    = 0;
	double                    m_card_ms  = 0;
};

namespace Detail {
inline std::atomic<bool> g_active {false};
void                     OnFrameEnd();
void                     OnInput();
void                     OnPresented(uint64_t frame);
} // namespace Detail

// Before the game runs. driver: null to only measure. name: for the log, what holds the game back.
void Start(Driver* driver, std::string_view name);
void Stop();

[[nodiscard]] inline bool Active() noexcept { return Detail::g_active.load(std::memory_order_relaxed); }

// The game's frame thread has done its work for a frame and hands it to the card.
inline void OnFrameEnd() {
	if (Active()) [[unlikely]] Detail::OnFrameEnd();
}
// A guest thread is about to read a controller. The first time that the frame thread does it in a frame begins the
// frame, for which it may have to wait here.
inline void OnInput() {
	if (Active()) [[unlikely]] Detail::OnInput();
}
[[nodiscard]] uint64_t Started() noexcept; // The newest frame begun, or 0.

// The GPU thread: the frame of the list that it runs, and see SubmissionOrder.
void                   BeginList(uint64_t frame) noexcept;
[[nodiscard]] uint64_t ListFrame() noexcept;
[[nodiscard]] uint64_t Flip(uint64_t frame);
[[nodiscard]] Tag      NextSubmission();
// Whatever thread submits.
void BeforeSubmit(const Tag& tag);
void AfterSubmit(const Tag& tag);

// The present thread, once Windows has the frame's own picture.
inline void OnPresented(uint64_t frame) {
	if (Active()) [[unlikely]] Detail::OnPresented(frame);
}
// From a frame's start to the end of its work on the card, by the driver's clock.
void AddCardTime(double ms);

[[nodiscard]] double      RecentMs();  // From controller read to present, of the last frames. 0: not known.
[[nodiscard]] std::string TakePage();  // A line for the performance log, of the frames since the last call.
[[nodiscard]] std::string SummaryText(); // Of the whole run, or "".

} // namespace Common::FrameLatency

#endif // KYTY_COMMON_FRAME_LATENCY_H_
