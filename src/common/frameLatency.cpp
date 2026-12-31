#include "common/frameLatency.h"

#include "common/guestPause.h"
#include "common/longFrames.h"
#include "common/timer.h"

#include <algorithm>
#include <cmath>
#include <fmt/format.h>
#include <mutex>
#include <utility>

namespace Common::FrameLatency {
namespace {

// The game's frame thread is at most two frames ahead of the GPU thread. More of them begun without a flip means
// that it shows nothing new, and then there is nothing to wait for.
constexpr uint64_t MAX_AHEAD = 4;

struct Input {
	std::atomic<uint64_t> frame {0};
	std::atomic<uint64_t> ns {0};
};

std::atomic<Driver*>  g_driver {nullptr};
std::string           g_name; // Set by Start.
std::atomic<uint64_t> g_started {0};
std::atomic<uint64_t> g_flipped {0};
std::atomic<uint64_t> g_list {0};
SubmissionOrder       g_order; // Of the threads that record for the GPU thread, one at a time.
std::array<Input, 64> g_inputs; // By frame.
std::atomic<double>   g_recent_ms {0};
std::mutex            g_stats_mutex;
Stats                 g_page;
Stats                 g_run;

thread_local bool t_frame_ended = false;

template <typename Func>
void Add(Func&& add) {
	const std::scoped_lock lock(g_stats_mutex);
	add(g_page);
	add(g_run);
}

void Note(Mark mark, uint64_t frame) {
	if (auto* driver = g_driver.load(std::memory_order_acquire); driver != nullptr) {
		driver->Note(mark, frame);
	}
}

} // namespace

uint64_t SubmissionOrder::Flip(uint64_t frame) {
	if (frame <= m_flipped) {
		return 0;
	}
	m_flipped = m_ending = frame;
	return frame;
}

Tag SubmissionOrder::Next(uint64_t started) {
	const auto ending = std::exchange(m_ending, 0);
	const auto frame  = ending != 0 ? ending : std::max(m_tagged, std::min(m_flipped + 1, started));
	const bool first  = std::exchange(m_tagged, frame) != frame;
	return {frame, first, ending != 0};
}

void Stats::AddPresent(double ms) {
	m_by_ms[static_cast<size_t>(std::clamp(ms, 0.0, static_cast<double>(m_by_ms.size() - 1)))]++;
	m_ms += ms;
	m_frames++;
}

void Stats::AddSleep(double ms, bool limit) {
	m_slept_ms += ms;
	m_sleeps++;
	m_limits += limit ? 1 : 0;
}

void Stats::AddCard(double ms) {
	m_card_ms += ms;
	m_cards++;
}

double Stats::Percentile(uint32_t percent) const {
	const auto wanted = (static_cast<uint64_t>(m_frames) * percent + 99) / 100;
	uint64_t   seen   = 0;
	for (size_t ms = 0; ms < m_by_ms.size(); ++ms) {
		seen += m_by_ms[ms];
		if (seen >= wanted && seen != 0) {
			return static_cast<double>(ms);
		}
	}
	return 0;
}

std::string Stats::Text() const {
	auto text = fmt::format("{:.1f} ms on average, median {:.0f}, 95 % within {:.0f}, {} frames",
	                        m_ms / std::max(m_frames, 1u), Percentile(50), Percentile(95) + 1, m_frames);
	if (m_sleeps != 0) {
		text += fmt::format("; the game was held back {:.1f} ms per frame, {} times up to the limit",
		                    m_slept_ms / m_sleeps, m_limits);
	}
	if (m_cards != 0) {
		text += fmt::format("; NVIDIA's driver: {:.1f} ms from the read to the end of the card's work",
		                    m_card_ms / m_cards);
	}
	return text;
}

void Start(Driver* driver, std::string_view name) {
	{
		const std::scoped_lock lock(g_stats_mutex);
		g_name = name;
		g_page = g_run = {};
	}
	g_order = {};
	g_started = g_flipped = g_list = 0;
	g_recent_ms                    = 0;
	for (auto& input: g_inputs) {
		input.frame = 0;
	}
	g_driver.store(driver, std::memory_order_release);
	Detail::g_active.store(true, std::memory_order_release);
}

void Stop() {
	Detail::g_active = false;
	g_driver         = nullptr;
}

void Detail::OnFrameEnd() {
	if (!std::exchange(t_frame_ended, true)) {
		if (const auto frame = Started(); frame != 0) {
			Note(Mark::SimulationEnd, frame);
		}
	}
}

void Detail::OnInput() {
	if (!LongFrames::IsThread(LongFrames::Who::Game) || !std::exchange(t_frame_ended, false)) {
		return;
	}
	const auto frame = Started() + 1;
	if (auto* driver = g_driver.load(std::memory_order_acquire); driver != nullptr) {
		const bool   may_wait = GuestPause::PausedForNs() == 0 &&
		                        frame - g_flipped.load(std::memory_order_relaxed) <= MAX_AHEAD;
		const auto   start = Common::SteadyNs();
		const bool   limit = driver->Begin(frame, may_wait);
		const double ms    = static_cast<double>(Common::SteadyNs() - start) / 1e6;
		Add([&](Stats& stats) { stats.AddSleep(ms, limit); });
	}
	auto& input = g_inputs[frame % g_inputs.size()];
	input.ns.store(GuestPause::GuestNs(), std::memory_order_relaxed);
	input.frame.store(frame, std::memory_order_release);
	g_started.store(frame, std::memory_order_release);
	Note(Mark::SimulationStart, frame);
	Note(Mark::InputSample, frame);
}

uint64_t Started() noexcept {
	return g_started.load(std::memory_order_acquire);
}

void BeginList(uint64_t frame) noexcept {
	g_list.store(frame, std::memory_order_relaxed);
}

uint64_t ListFrame() noexcept {
	return g_list.load(std::memory_order_relaxed);
}

uint64_t Flip(uint64_t frame) {
	frame = g_order.Flip(frame);
	if (frame != 0) {
		g_flipped.store(frame, std::memory_order_relaxed);
	}
	return frame;
}

Tag NextSubmission() {
	return g_order.Next(Started());
}

void BeforeSubmit(const Tag& tag) {
	if (tag.first) {
		Note(Mark::RenderSubmitStart, tag.frame);
	}
}

void AfterSubmit(const Tag& tag) {
	if (tag.last) {
		Note(Mark::RenderSubmitEnd, tag.frame);
	}
}

void Detail::OnPresented(uint64_t frame) {
	const auto& input = g_inputs[frame % g_inputs.size()];
	if (frame == 0 || input.frame.load(std::memory_order_acquire) != frame) {
		return;
	}
	const auto ms = static_cast<double>(GuestPause::GuestNs() - input.ns.load(std::memory_order_relaxed)) / 1e6;
	const auto recent = g_recent_ms.load(std::memory_order_relaxed);
	g_recent_ms.store(recent == 0 ? ms : std::lerp(recent, ms, 1.0 / 16), std::memory_order_relaxed);
	Add([ms](Stats& stats) { stats.AddPresent(ms); });
}

void AddCardTime(double ms) {
	Add([ms](Stats& stats) { stats.AddCard(ms); });
}

double RecentMs() {
	return Active() ? g_recent_ms.load(std::memory_order_relaxed) : 0;
}

static std::string Line(const Stats& stats) {
	return stats.Frames() == 0
	           ? std::string()
	           : fmt::format("FRAME_LATENCY, from the game's controller read to the present of that frame, {}: {}\n",
	                         g_name, stats.Text());
}

std::string TakePage() {
	const std::scoped_lock lock(g_stats_mutex);
	auto                   line = Line(std::exchange(g_page, {}));
	return line.empty() ? line : "  " + line;
}

std::string SummaryText() {
	const std::scoped_lock lock(g_stats_mutex);
	return Line(g_run);
}

} // namespace Common::FrameLatency
