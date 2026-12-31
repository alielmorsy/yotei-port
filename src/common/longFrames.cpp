#include "common/longFrames.h"

#include "common/common.h"
#include "common/compileLimit.h"
#include "common/guestPause.h"
#include "common/logging/log.h"
#include "common/threads.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fmt/format.h>
#include <functional>
#include <future>
#include <iterator>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
// clang-format off
#include <psapi.h>
#include <pdh.h>
#include <pdhmsg.h>
// clang-format on
#pragma comment(lib, "pdh.lib")
#endif

namespace Common::LongFrames {

namespace {

using Clock = std::chrono::steady_clock;

const auto g_start = Clock::now();

const char* Name(Part part) {
	switch (part) {
		case Part::NoList: return "no work from the game";
		case Part::Labels: return "all lists wait for labels";
		case Part::Card: return "waiting for the card";
		case Part::Readback: return "readbacks";
		case Part::Ring: return "upload memory in use";
		case Part::GpuThread: return "waiting for the GPU thread";
		case Part::Recorder: return "waiting for the recording thread";
		case Part::DrawThreads: return "waiting for the draw threads";
		case Part::Compile: return "compiles";
		case Part::Load: return "pipeline loads";
		case Part::Submit: return "submits";
		case Part::Protect: return "page protection";
		case Part::PageLock: return "locks of the page tracker";
		case Part::TrackerLock: return "locks of the memory tracker or the textures";
		case Part::VideoMemory: return "allocating video memory";
		case Part::VideoMemoryFull: return "out of video memory";
		case Part::SparseBind: return "sparse binds";
		case Part::Eviction: return "evictions";
		case Part::Unmap: return "unmaps";
		case Part::Prefetch: return "prefetches";
		case Part::Files: return "file reads";
		case Part::FlipSlot: return "full flip queue";
		case Part::Paused: return "pause for compiles";
		case Part::Acquire: return "acquire";
		case Part::Present: return "present";
		case Part::Look: return "memory map";
		case Part::Trim: return "texture trimming";
		case Part::Save: return "saving the pipeline cache";
		case Part::Profile: return "writing the profile";
		case Part::Free: return "freeing video memory";
		case Part::Ran: return "running";
		case Part::Unknown: return "unknown";
		case Part::Count: break;
	}
	return "?";
}

std::string Name(const Cause& cause) {
	switch (cause.who) {
		case Who::Gpu:
			return cause.part == Part::Paused ? Name(cause.part) : std::string("GPU thread: ") + Name(cause.part);
		case Who::Recorder: return std::string("recording thread: ") + Name(cause.part);
		case Who::Game: return std::string("game: ") + Name(cause.part);
		case Who::Completion: return "one submission on the card";
		default: return Name(cause.part);
	}
}

Part Largest(const Frame& frame, Who who) {
	const auto& parts = frame.parts[static_cast<size_t>(who)];
	return static_cast<Part>(std::ranges::max_element(parts) - parts.begin());
}

// What the present thread compares, in ticks.
struct Sample {
	struct Thread {
		std::array<uint64_t, WaitCount> parts {};
		uint64_t                        ran    = 0; // Outside of RunningScopes.
		void*                           handle = nullptr;
	};
	Clock::time_point             time {};
	uint64_t                      ticks = 0;
	std::array<Thread, WhoCount>  threads {};
	uint64_t                      paused_ns    = 0;
	uint64_t                      upload_bytes = 0;
	uint64_t                      file_bytes   = 0;
	uint64_t                      page_faults  = 0;
	uint64_t                      allocated = 0, allocated_bytes = 0, freed = 0, freed_bytes = 0;
	std::array<Amount, ThingCount> things {};
	uint64_t                      longest      = 0; // Of the completion thread.
};

uint64_t CyclesOf([[maybe_unused]] void* thread) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	ULONG64 cycles = 0;
	if (thread != nullptr && QueryThreadCycleTime(thread, &cycles) != 0) {
		return cycles;
	}
#endif
	return 0;
}

Sample Take() {
	Sample sample;
	for (size_t who = 0; who < WhoCount; ++who) {
		auto& track  = Detail::g_tracks[who];
		auto& thread = sample.threads[who];
		for (size_t part = 0; part < WaitCount; ++part) {
			thread.parts[part] = track.done[part].load(std::memory_order_acquire);
		}
		const auto current = track.current.load(std::memory_order_relaxed);
		const auto now     = Detail::Ticks();
		if (const auto since = current >> Detail::PartBits; current != 0 && since < now) {
			thread.parts[current & ((1u << Detail::PartBits) - 1u)] += now - since;
		}
		if (who == static_cast<size_t>(Who::Gpu) || who == static_cast<size_t>(Who::Game)) {
			thread.handle     = track.thread.load(std::memory_order_acquire);
			const auto inside = track.ran_inside.load(std::memory_order_acquire);
			const auto cycles = CyclesOf(thread.handle);
			thread.ran        = cycles - std::min(inside, cycles);
		}
	}
	auto& completion    = Detail::g_tracks[static_cast<size_t>(Who::Completion)];
	const auto current  = completion.current.load(std::memory_order_relaxed);
	sample.time         = Clock::now();
	sample.ticks        = Detail::Ticks();
	sample.longest      = completion.longest.exchange(0, std::memory_order_relaxed);
	if (const auto since = current >> Detail::PartBits; current != 0 && since < sample.ticks) {
		sample.longest = std::max(sample.longest, sample.ticks - since);
	}
	sample.paused_ns    = GuestPause::PausedInAllNs();
	sample.upload_bytes = Detail::g_upload_bytes.load(std::memory_order_relaxed);
	sample.file_bytes   = Detail::g_file_bytes.load(std::memory_order_relaxed);
	sample.allocated       = Detail::g_allocated.pieces.load(std::memory_order_relaxed);
	sample.allocated_bytes = Detail::g_allocated.bytes.load(std::memory_order_relaxed);
	sample.freed           = Detail::g_freed.pieces.load(std::memory_order_relaxed);
	sample.freed_bytes     = Detail::g_freed.bytes.load(std::memory_order_relaxed);
	for (size_t thing = 0; thing < ThingCount; ++thing) {
		const auto& noted    = Detail::g_things[thing];
		sample.things[thing] = {noted.pieces.load(std::memory_order_relaxed), noted.bytes.load(std::memory_order_relaxed)};
	}
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	PROCESS_MEMORY_COUNTERS memory {};
	if (K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)) != 0) {
		sample.page_faults = memory.PageFaultCount;
	}
#endif
	return sample;
}

Frame Compare(const Sample& before, const Sample& after) {
	const auto since = [](uint64_t from, uint64_t to) { return to > from ? to - from : 0; };
	Frame      frame;
	frame.at_s = std::chrono::duration<double>(after.time - g_start).count();
	frame.ms   = std::chrono::duration<double, std::milli>(after.time - before.time).count();
	const auto scale = frame.ms / static_cast<double>(std::max<uint64_t>(since(before.ticks, after.ticks), 1));
	const auto ms    = [scale](uint64_t ticks) { return static_cast<float>(static_cast<double>(ticks) * scale); };
	for (size_t who = 0; who < WhoCount; ++who) {
		for (size_t part = 0; part < WaitCount; ++part) {
			frame.parts[who][part] = ms(since(before.threads[who].parts[part], after.threads[who].parts[part]));
		}
		if (before.threads[who].handle != after.threads[who].handle) {
			continue; // Another thread.
		}
		// The thread is on a core all the time in these, and they are too many to ask Windows each time.
		float ran = ms(since(before.threads[who].ran, after.threads[who].ran));
		for (const auto part: {Part::Protect, Part::PageLock, Part::TrackerLock, Part::DrawThreads}) {
			ran -= frame.Of(static_cast<Who>(who), part);
		}
		frame.ran[who] = std::max(ran, 0.0f);
	}
	frame.paused_ms        = static_cast<float>(static_cast<double>(since(before.paused_ns, after.paused_ns)) / 1e6);
	frame.submission_ms    = ms(after.longest);
	frame.upload_bytes     = since(before.upload_bytes, after.upload_bytes);
	frame.file_bytes       = since(before.file_bytes, after.file_bytes);
	frame.allocated        = since(before.allocated, after.allocated);
	frame.allocated_bytes  = since(before.allocated_bytes, after.allocated_bytes);
	frame.freed            = since(before.freed, after.freed);
	frame.freed_bytes      = since(before.freed_bytes, after.freed_bytes);
	for (size_t thing = 0; thing < ThingCount; ++thing) {
		frame.things[thing] = {since(before.things[thing].pieces, after.things[thing].pieces),
		                       since(before.things[thing].bytes, after.things[thing].bytes)};
	}
	frame.page_faults      = static_cast<uint32_t>(after.page_faults - before.page_faults); // Windows counts to 2^32.
	frame.card_over_budget = Detail::g_card_over_budget.load(std::memory_order_relaxed);
	Attribute(frame);
	return frame;
}

struct Lines {
	std::array<Frame, Summary::MaxLines> frames;
	std::atomic<uint32_t>                count {0};
};
Lines      g_lines;
std::mutex g_summary_mutex; // Of the present thread, and taken by another only for a page of the log and at shutdown.
Summary    g_summary;
PartSums   g_game_parts;
// Kept from the first TakeFrameTimes on, with the same mutex.
struct FrameTimes {
	Intervals game, shown, pictures;
	FramePage page;
};
FrameTimes        g_frame_times;
std::atomic<bool> g_keeps_times {false};

// Its own `last` for each kind of event, whose thread may change.
void AddInterval(Intervals FrameTimes::* kind, std::optional<Clock::time_point>& last) {
	if (!g_keeps_times.load(std::memory_order_relaxed)) [[likely]] {
		return;
	}
	const auto       now = Clock::now();
	std::scoped_lock lock(g_summary_mutex);
	if (last) {
		(g_frame_times.*kind).Add(std::chrono::duration<double, std::milli>(now - *last).count());
	}
	last = now;
}
bool       g_summary_printed = false;

// A console that somebody selects text in, or a slow disk, must not keep the present thread waiting.
void WriteLines() {
	Thread::SetCurrentPriorityBelowNormal();
	for (uint32_t written = 0; written < Summary::MaxLines;) {
		g_lines.count.wait(written, std::memory_order_acquire);
		for (const auto end = g_lines.count.load(std::memory_order_acquire); written < end; ++written) {
			const auto memory = QueryVideoMemory();
			const auto places = memory.on_card == 0
			                        ? std::string {}
			                        : fmt::format(", by Windows {} MB on the card and {} MB in system memory",
			                                      memory.on_card >> 20u, memory.in_system >> 20u);
			Log::WriteToConsoleAndLog(fmt::format("{}{}, {:.1f} GB of RAM free\n", Describe(g_lines.frames[written]),
			                                      places, static_cast<double>(FreeMemoryBytes()) / (1u << 30u)));
		}
	}
}

void Note(const Frame& frame) {
	std::scoped_lock lock(g_summary_mutex);
	if (g_summary_printed || !g_summary.Add(frame)) {
		return;
	}
	const auto line = g_lines.count.load(std::memory_order_relaxed);
	if (line == 0) {
		std::thread(WriteLines).detach();
	}
	g_lines.frames[line] = frame;
	g_lines.count.store(line + 1u, std::memory_order_release);
	g_lines.count.notify_one();
}

} // namespace

uint64_t Detail::OwnCycles() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return CyclesOf(GetCurrentThread());
#else
	return 0;
#endif
}

void Watch(Who who) noexcept {
	auto& track = Detail::g_tracks[static_cast<size_t>(who)];
	if (Detail::t_track != nullptr && Detail::t_track != &track) {
		return;
	}
	Detail::t_track = &track;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// Kept, as the present thread can use it at any time. There is one for each watched thread.
	thread_local const HANDLE own = [] {
		HANDLE handle = nullptr;
		(void)DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &handle,
		                      THREAD_QUERY_LIMITED_INFORMATION, FALSE, 0);
		return handle;
	}();
	if (track.thread.load(std::memory_order_relaxed) != own) {
		track.thread.store(own, std::memory_order_release);
	}
#endif
}

bool IsLong(double ms, double average_ms) {
	return ms > 150.0 || (ms > 100.0 && average_ms > 0.0 && ms >= 3.0 * average_ms);
}

void Attribute(Frame& frame) {
	const auto length = static_cast<float>(frame.ms);
	for (const auto who: {Who::Gpu, Who::Game}) {
		float rest = length;
		for (size_t part = 0; part < WaitCount; ++part) {
			rest -= frame.parts[static_cast<size_t>(who)][part];
		}
		rest                         = std::max(rest, 0.0f);
		frame.Of(who, Part::Ran)     = std::min(frame.ran[static_cast<size_t>(who)], rest);
		frame.Of(who, Part::Unknown) = rest - frame.Of(who, Part::Ran);
	}

	const auto half = length / 2.0f;
	// During these there is no new picture, whatever the other threads do.
	if (frame.paused_ms >= half) {
		frame.cause = {Who::Gpu, Part::Paused};
		return;
	}
	const auto acquire = frame.Of(Who::Present, Part::Acquire);
	const auto present = frame.Of(Who::Present, Part::Present);
	if (acquire + present >= half) {
		frame.cause = {Who::Present, acquire > present ? Part::Acquire : Part::Present};
		return;
	}
	const auto part = Largest(frame, Who::Gpu);
	frame.cause     = {Who::Gpu, part};
	if (part == Part::Recorder) {
		const auto next = Largest(frame, Who::Recorder);
		if (frame.Of(Who::Recorder, next) >= frame.Of(Who::Gpu, part) / 2.0f) {
			frame.cause = {Who::Recorder, next};
		}
	} else if (part == Part::NoList || part == Part::Labels || part == Part::Card) {
		if (frame.submission_ms >= half) {
			frame.cause = {Who::Completion, Part::Card};
		} else if (part == Part::NoList) {
			frame.cause = {Who::Game, Largest(frame, Who::Game)};
		}
	}
}

std::string Describe(const Frame& frame) {
	std::string text = fmt::format("Long frame at {:.1f} s: {:.0f} ms, {}", frame.at_s, frame.ms, Name(frame.cause));
	const auto  list = [&](Who who) {
		std::vector<std::pair<float, Part>> parts;
		for (size_t part = 0; part < PartCount; ++part) {
			const auto ms      = frame.parts[static_cast<size_t>(who)][part];
			const bool unknown = static_cast<Part>(part) == Part::Unknown && (who == Who::Gpu || who == Who::Game);
			if (ms >= 1.0f || unknown) {
				parts.emplace_back(ms, static_cast<Part>(part));
			}
		}
		std::ranges::stable_sort(parts, std::greater {}, &std::pair<float, Part>::first);
		std::string out;
		for (const auto& [ms, part]: parts) {
			fmt::format_to(std::back_inserter(out), "{}{} {:.0f}", out.empty() ? "" : ", ", Name(part), ms);
		}
		return out;
	};
	const auto add = [&](std::string_view name, const std::string& parts) {
		if (!parts.empty()) {
			fmt::format_to(std::back_inserter(text), " | {}: {}", name, parts);
		}
	};
	add("GPU thread", list(Who::Gpu));
	add("recording thread", list(Who::Recorder));
	add("game's frame thread", list(Who::Game));
	std::string beside;
	for (const auto who: {Who::Present, Who::MemoryMap, Who::Files, Who::Store, Who::Profile, Who::Free}) {
		if (const auto parts = list(who); !parts.empty()) {
			beside += (beside.empty() ? "" : ", ") + parts;
		}
	}
	add("beside them", beside);
	if (frame.paused_ms >= 1.0f) {
		fmt::format_to(std::back_inserter(text), " | game paused {:.0f}", frame.paused_ms);
	}
	// Windows faults in the pages of new video memory. Many more hint at blocks that it moved out of the card.
	const auto faulted = frame.page_faults * 4096;
	fmt::format_to(std::back_inserter(text),
	               " | longest wait for one submission {:.0f}, uploads {} MB, files {} MB, {} page faults ({} MB more "
	               "than allocated), video memory allocated {}x {} MB, freed {}x {} MB{}", frame.submission_ms,
	               frame.upload_bytes >> 20u, frame.file_bytes >> 20u, frame.page_faults,
	               (faulted - std::min(faulted, frame.allocated_bytes)) >> 20u, frame.allocated,
	               frame.allocated_bytes >> 20u, frame.freed, frame.freed_bytes >> 20u,
	               frame.card_over_budget ? ", video memory over its budget" : "");
	return text;
}

void PartSums::Add(const Frame& frame, Who who) {
	for (size_t part = 0; part < PartCount; ++part) {
		m_parts[part] += frame.parts[static_cast<size_t>(who)][part];
	}
	m_ms += frame.ms;
	m_frames++;
}

std::string PartSums::Text() const {
	const double                         frames = std::max(m_frames, 1u);
	std::vector<std::pair<double, Part>> parts;
	for (size_t part = 0; part < PartCount; ++part) {
		if (const auto ms = m_parts[part] / frames; ms >= 0.05) {
			parts.emplace_back(ms, static_cast<Part>(part));
		}
	}
	std::ranges::stable_sort(parts, std::greater {}, &std::pair<double, Part>::first);
	std::string text = fmt::format("{} frames of {:.1f} ms", m_frames, m_ms / frames);
	for (const auto& [ms, part]: parts) {
		fmt::format_to(std::back_inserter(text), " | {} {:.1f}", Name(part), ms);
	}
	return text;
}

static double At(const std::vector<double>& sorted, double share) {
	return sorted.empty() ? 0.0 : sorted[static_cast<size_t>(share * static_cast<double>(sorted.size() - 1) + 0.5)];
}

double Intervals::Median() const {
	auto sorted = m_ms;
	std::ranges::sort(sorted);
	return At(sorted, 0.5);
}

std::string Intervals::Text() const {
	auto sorted = m_ms;
	std::ranges::sort(sorted);
	const auto median = At(sorted, 0.5);
	double     change = 0.0;
	for (size_t i = 1; i < m_ms.size(); ++i) {
		change += std::abs(m_ms[i] - m_ms[i - 1]);
	}
	const auto over = [&](double times) {
		return std::ranges::count_if(sorted, [&](double ms) { return ms > times * median; });
	};
	return fmt::format("{} median {:.1f} p95 {:.1f} p99 {:.1f} longest {:.1f}, change {:.1f}, over 1.5x {} 2x {}",
	                   sorted.size(), median, At(sorted, 0.95), At(sorted, 0.99), At(sorted, 1.0),
	                   change / static_cast<double>(std::max<size_t>(m_ms.size(), 2) - 1), over(1.5), over(2.0));
}

std::string FramePage::Text() const {
	Intervals all;
	for (const auto& frame: m_frames) {
		all.Add(frame.ms);
	}
	const auto                median = all.Median();
	std::vector<const Frame*> slow;
	double                    count = 0, usual_ms = 0;
	// Of a frame, in one order for all: pieces, bytes.
	const auto amounts = [](auto& frame) {
		return std::array {&frame.upload_bytes, &frame.file_bytes, &frame.page_faults, &frame.allocated,
		                   &frame.allocated_bytes, &frame.freed, &frame.freed_bytes};
	};
	std::array<double, 7>                               usual_amounts {};
	std::array<std::array<double, PartCount>, WhoCount> usual_parts {};
	std::array<std::array<double, 2>, ThingCount>       usual_things {};
	for (const auto& frame: m_frames) {
		if (frame.ms > 1.5 * median) {
			slow.push_back(&frame);
			continue;
		}
		count++;
		usual_ms += frame.ms;
		const auto of = amounts(frame);
		for (size_t i = 0; i < of.size(); ++i) usual_amounts[i] += static_cast<double>(*of[i]);
		for (size_t thing = 0; thing < ThingCount; ++thing) {
			usual_things[thing][0] += static_cast<double>(frame.things[thing].pieces);
			usual_things[thing][1] += static_cast<double>(frame.things[thing].bytes);
		}
		for (size_t who = 0; who < WhoCount; ++who) {
			for (size_t part = 0; part < PartCount; ++part) usual_parts[who][part] += frame.parts[who][part];
		}
	}
	const auto mean = [&](double sum) { return sum / std::max(count, 1.0); };
	std::ranges::stable_sort(slow, std::greater {}, &Frame::ms);
	slow.resize(std::min(slow.size(), MaxSlow));
	std::ranges::sort(slow, {}, &Frame::at_s);
	std::string text;
	constexpr std::array<std::string_view, WhoCount> Names {
	    "GPU thread", "recording thread", "game", "present", "completion", "memory map", "files", "store", "profile",
	    "freeing"};
	for (const auto* frame: slow) {
		fmt::format_to(std::back_inserter(text), "    SLOW_FRAME at {:.1f} s: {:.0f} ms, usual {:.0f}, {} | more or less than usual:",
		               frame->at_s, frame->ms, mean(usual_ms), Name(frame->cause));
		for (size_t who = 0; who < WhoCount; ++who) {
			std::vector<std::pair<double, Part>> parts;
			for (size_t part = 0; part < PartCount; ++part) {
				const auto more = frame->parts[who][part] - mean(usual_parts[who][part]);
				if (std::abs(more) >= 2.0) parts.emplace_back(more, static_cast<Part>(part));
			}
			if (parts.empty()) {
				continue;
			}
			std::ranges::stable_sort(parts, std::greater {}, &std::pair<double, Part>::first);
			fmt::format_to(std::back_inserter(text), " {}:", Names[who]);
			for (const auto& [more, part]: parts) {
				fmt::format_to(std::back_inserter(text), " {} {:+.0f}", Name(part), more);
			}
			text += ';';
		}
		// The frame's, then the usual ones.
		constexpr double MB     = 1u << 20u;
		const auto       amount = [&](std::string_view name, double now, double before) {
			if (now >= 0.05 || before >= 0.05) {
				fmt::format_to(std::back_inserter(text), ", {} {:.1f}/{:.1f}", name, now, before);
			}
		};
		const auto of = amounts(*frame);
		fmt::format_to(std::back_inserter(text), " | this/usual: longest submission {:.0f}", frame->submission_ms);
		constexpr std::array<std::pair<std::string_view, double>, 7> Amounts {
		    {{"uploads MB", MB}, {"files MB", MB}, {"page faults", 1.0}, {"memory pieces", 1.0}, {"MB", MB},
		     {"memory pieces freed", 1.0}, {"MB", MB}}};
		for (size_t i = 0; i < Amounts.size(); ++i) {
			const auto& [name, unit] = Amounts[i];
			amount(name, static_cast<double>(*of[i]) / unit, mean(usual_amounts[i]) / unit);
		}
		constexpr std::array<std::string_view, ThingCount> Things {"images loaded", "images made", "images freed",
		                                                           "buffers made", "log pages"};
		for (size_t thing = 0; thing < ThingCount; ++thing) {
			amount(Things[thing], static_cast<double>(frame->things[thing].pieces), mean(usual_things[thing][0]));
			amount("MB", static_cast<double>(frame->things[thing].bytes) / MB, mean(usual_things[thing][1]) / MB);
		}
		if (frame->paused_ms >= 1.0f) {
			fmt::format_to(std::back_inserter(text), ", game paused {:.0f}", frame->paused_ms);
		}
		text += '\n';
	}
	return text;
}

bool Summary::Add(const Frame& frame) {
	const auto add = [&](Sum& sum) {
		sum.frames++;
		sum.ms += frame.ms;
	};
	add(m_all);
	add(m_causes[static_cast<size_t>(frame.cause.who)][static_cast<size_t>(frame.cause.part)]);
	const auto place =
	    std::ranges::find_if(m_longest, [&](const Longest& other) { return other.ms < frame.ms; });
	if (place != m_longest.end()) {
		std::move_backward(place, m_longest.end() - 1, m_longest.end());
		*place = {frame.at_s, frame.ms, frame.cause};
	}
	return m_all.frames <= MaxLines;
}

void Summary::Count(bool is_long, bool memory) {
	auto& share = m_shares[is_long ? 1 : 0];
	share.frames++;
	share.memory += memory ? 1 : 0;
}

std::string Summary::Text() const {
	if (m_all.frames == 0) {
		return "Long frames: none\n";
	}
	std::string text = fmt::format("Long frames: {}, {:.1f} s together{}\n", m_all.frames, m_all.ms / 1000.0,
	                               m_all.frames > MaxLines ? fmt::format(", the first {} have a line", MaxLines)
	                                                       : std::string {});
	std::vector<std::pair<Sum, Cause>> causes;
	for (size_t who = 0; who < WhoCount; ++who) {
		for (size_t part = 0; part < PartCount; ++part) {
			if (const auto& sum = m_causes[who][part]; sum.frames != 0) {
				causes.push_back({sum, {static_cast<Who>(who), static_cast<Part>(part)}});
			}
		}
	}
	std::ranges::sort(causes, std::greater {}, [](const auto& cause) { return cause.first.ms; });
	for (const auto& [sum, cause]: causes) {
		fmt::format_to(std::back_inserter(text), "Long frames: {} of {:.1f} s mainly by {}\n", sum.frames,
		               sum.ms / 1000.0, Name(cause));
	}
	if (const auto& [ordinary, slow] = m_shares; ordinary.frames != 0 && slow.frames != 0) {
		const auto percent = [](const Share& share) {
			return 100.0 * static_cast<double>(share.memory) / static_cast<double>(share.frames);
		};
		fmt::format_to(std::back_inserter(text),
		               "Long frames: video memory was allocated or freed in {} of {} ({:.1f} %), and in {} of {} "
		               "other frames ({:.1f} %)\n",
		               slow.memory, slow.frames, percent(slow), ordinary.memory, ordinary.frames,
		               percent(ordinary));
	}
	for (const auto& frame: m_longest) {
		if (frame.ms > 0) {
			fmt::format_to(std::back_inserter(text), "Long frames: {:.0f} ms at {:.1f} s, {}\n", frame.ms, frame.at_s,
			               Name(frame.cause));
		}
	}
	return text;
}

void OnFlip() {
	static Sample last;
	static double average_ms = 0;
	const auto    now        = Take();
	if (last.ticks != 0) {
		const auto ms = std::chrono::duration<double, std::milli>(now.time - last.time).count();
		const bool is_long = IsLong(ms, average_ms);
		const auto frame   = Compare(last, now);
		{
			std::scoped_lock lock(g_summary_mutex);
			g_game_parts.Add(frame, Who::Game);
			if (g_keeps_times.load(std::memory_order_relaxed)) {
				g_frame_times.shown.Add(ms);
				g_frame_times.page.Add(frame);
			}
			g_summary.Count(is_long, now.allocated != last.allocated || now.freed != last.freed);
		}
		if (is_long) [[unlikely]] {
			Note(frame);
		}
		average_ms = average_ms > 0 ? average_ms * 0.95 + ms * 0.05 : ms;
	}
	last = now;
}

void OnGameFrame() {
	static std::optional<Clock::time_point> last;
	AddInterval(&FrameTimes::game, last);
}

void OnPicture() {
	static std::optional<Clock::time_point> last;
	AddInterval(&FrameTimes::pictures, last);
}

std::string TakeFrameTimes() {
	FrameTimes times;
	{
		std::scoped_lock lock(g_summary_mutex);
		times = std::exchange(g_frame_times, {});
	}
	NoteThing(Thing::LogPage, 0);
	if (!g_keeps_times.exchange(true, std::memory_order_relaxed)) {
		return {};
	}
	return fmt::format("  FRAME_TIMES in ms, how many: the game ends a frame {} | it is shown {} | pictures handed to "
	                   "Windows, with generated ones {}\n{}",
	                   times.game.Text(), times.shown.Text(), times.pictures.Text(), times.page.Text());
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
namespace {

struct MemoryCounters {
	PDH_HQUERY                  query = nullptr; // Null if there are none.
	std::array<PDH_HCOUNTER, 2> counters {};     // On the card, in system memory.
};

MemoryCounters OpenMemoryCounters() {
	MemoryCounters opened;
	if (PdhOpenQueryW(nullptr, 0, &opened.query) != ERROR_SUCCESS) {
		return {};
	}
	// One instance per card.
	const auto prefix = L"\\GPU Process Memory(pid_" + std::to_wstring(GetCurrentProcessId()) + L"_*)\\";
	if (PdhAddEnglishCounterW(opened.query, (prefix + L"Dedicated Usage").c_str(), 0, &opened.counters[0]) !=
	        ERROR_SUCCESS ||
	    PdhAddEnglishCounterW(opened.query, (prefix + L"Shared Usage").c_str(), 0, &opened.counters[1]) !=
	        ERROR_SUCCESS) {
		PdhCloseQuery(opened.query);
		return {};
	}
	return opened;
}

uint64_t SumOf(PDH_HCOUNTER counter) {
	DWORD bytes = 0, count = 0;
	if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &bytes, &count, nullptr) !=
	    static_cast<PDH_STATUS>(PDH_MORE_DATA)) {
		return 0;
	}
	// The names lie behind the items.
	std::vector<PDH_FMT_COUNTERVALUE_ITEM_W> items(bytes / sizeof(PDH_FMT_COUNTERVALUE_ITEM_W) + 1);
	if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &bytes, &count, items.data()) != ERROR_SUCCESS) {
		return 0;
	}
	uint64_t sum = 0;
	for (DWORD item = 0; item < count; ++item) {
		sum += static_cast<uint64_t>(items[item].FmtValue.largeValue);
	}
	return sum;
}

} // namespace
#endif

VideoMemory QueryVideoMemory() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	static std::mutex       mutex;
	const std::scoped_lock  lock(mutex);
	static const auto       opening = std::async(std::launch::async, OpenMemoryCounters).share();
	if (opening.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
		return {};
	}
	const auto& [query, counters] = opening.get();
	if (query != nullptr && PdhCollectQueryData(query) == ERROR_SUCCESS) {
		return {.on_card = SumOf(counters[0]), .in_system = SumOf(counters[1])};
	}
#endif
	return {};
}

std::string TakeGameParts() {
	std::scoped_lock lock(g_summary_mutex);
	return std::exchange(g_game_parts, {}).Text();
}

void PrintSummary() {
	std::string text;
	{
		std::scoped_lock lock(g_summary_mutex);
		g_summary_printed = true;
		text              = g_summary.Text();
	}
	Log::WriteToConsoleAndLog(text);
}

} // namespace Common::LongFrames
