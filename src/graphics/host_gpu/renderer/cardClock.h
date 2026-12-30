#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CARDCLOCK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CARDCLOCK_H_

#include "graphics/host_gpu/dispatchFast.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// The card's time on our graphics queue, split by whose lists it worked on. The console runs those of the guest's
// compute queues beside its graphics work.
class GraphicsWork {
public:
	// counts_lists: whether the time of those lists is part of what Reach returns.
	explicit GraphicsWork(bool counts_lists): m_counts_lists(counts_lists) {}
	// Until then the card had nothing to do, or its time is counted already.
	void Begin(uint64_t time, bool compute) {
		m_at      = time;
		m_compute = compute;
	}
	// Returns the time worked in all.
	uint64_t Reach(uint64_t time) {
		if (time > m_at) {
			m_lists += m_compute ? time - m_at : 0;
			m_worked += !m_compute || m_counts_lists ? time - m_at : 0;
			m_at = time;
		}
		return m_worked;
	}
	// A list of another kind follows.
	void Change(uint64_t time, bool compute) {
		(void)Reach(time);
		m_compute = compute;
	}
	// That of the compute lists since the last call.
	[[nodiscard]] uint64_t TakeLists() { return std::exchange(m_lists, 0u); }

private:
	uint64_t   m_at = 0, m_worked = 0, m_lists = 0;
	bool       m_compute = false;
	const bool m_counts_lists;
};

// The time stamps that the guest lets its graphics queue write at the end of the pipe, all in ticks of its
// 100 MHz clock. The console writes the time at which the card gets there. Here a stamp is stored when the
// command thread reads its packet, long before, so it gets
//   the frame's first stamp + the time the card worked from there to this address when it last did.
// Once the card has done this frame too, the stamps still in memory are corrected by what it needed. Stamps of
// one frame are never before each other nor after the clock, and no frame begins before the last one's end.
//
// One time is not the true one on purpose: that of the pass whose stamps lie between those of the frame, the
// particles. By it and the frame's time the game draws them at full, half or quarter size. From LowestLevel on
// it gets a time that keeps it from going lower, see Given.
// All on the GPU thread, which also stores the stamps. See research/gpu-model-1229/design/CLOCK.md.
class CardClock {
public:
	// The smallest size of the particles: 0 full, 1 half, 2 quarter, which leaves the choice to the game.
	static constexpr int LowestLevel = 1;
	// Whether the guest's compute lists on our graphics queue are part of the times. The console runs them beside
	// the rest, but our card has to do them within the frame, so they do use up the budget. Without their 13 ms
	// the game saw room and drew its smoke at full size, 8 ms more in each frame.
	static constexpr bool CountsComputeLists = true;

	struct Correction {
		uint64_t address = 0;
		uint64_t stored  = 0; // What has to be there still.
		uint64_t value   = 0;
	};

	// Of a viewport, in pixels.
	struct Size {
		float width = 0, height = 0;
	};

	// A draw with this pixel shader is recorded. Only smoke tells the size of the particles: any other draw may
	// lie between it and the end of their pass, such as a shadow map of 1024x1024.
	void NoteDraw(uint64_t pixel_shader, Size size) {
		if (pixel_shader == SmokePixelShader) [[unlikely]] {
			m_smoke = size;
		}
	}

	// The value for a stamp that the command thread reached at `now`. number: for Measured. limits: otherwise it
	// gives nothing but true times. game_level: what the game says the size of its particles is, if known. It is
	// only compared.
	[[nodiscard]] uint64_t Stamp(uint64_t address, uint64_t now, uint64_t& number, bool limits = false,
	                             int game_level = -1) {
		return Next(address, now, number, limits, game_level);
	}

	// Between the stamps of two frames.
	void EndFrame() {
		m_smoke = {};
		if (!m_frames.empty()) {
			m_frames.back().ended = true;
		}
	}

	// The card came to a stamp after it had worked for `worked` in all. In the order of the stamps.
	void Measured(uint64_t number, uint64_t worked) {
		for (auto& frame: m_frames) {
			if (number >= frame.first && number - frame.first < frame.stamps.size()) {
				frame.stamps[number - frame.first].worked = worked;
				frame.changed                             = true;
				return;
			}
		}
	}

	// What to store in place of earlier stamps, now that more is measured.
	[[nodiscard]] std::vector<Correction> TakeCorrections(uint64_t now) {
		std::vector<Correction> corrections;
		// A frame that took longer than expected moves the ones after it. Cut short instead, it would look
		// cheaper than it was, and a game that chooses its effects by that chooses wrongly.
		uint64_t earliest = 0;
		now               = std::max(now, m_last);
		for (auto& frame: m_frames) {
			const auto first = frame.stamps.front().value;
			const auto begin = std::max(first, earliest);
			if (std::exchange(frame.changed, false) || begin != first) {
				Correct(frame, begin, now, corrections);
			}
			earliest = frame.stamps.back().value;
		}
		m_last = m_frames.empty() ? m_last : earliest;
		while (!m_frames.empty() && m_frames.front().ended && m_frames.front().stamps.back().worked) {
			const auto& stamps = m_frames.front().stamps;
			if (stamps.front().worked) {
				// Shrinks slowly, so that a pass that comes and goes still fits in.
				m_span = std::max(*stamps.back().worked - *stamps.front().worked, m_span - m_span / 16);
			}
			m_frames.pop_front();
		}
		return corrections;
	}

	void NoteRefused() noexcept { m_refused++; }    // A correction, as something else was in its place.
	void NoteCompute() noexcept { m_on_compute++; } // A stamp of a compute queue, which gets the plain clock.

	// Per pair of stamps 32 bytes apart, begin and end in the guest's own timers, what came out as the time
	// between them. Begins the sums anew.
	// lists: ticks of GraphicsWork::TakeLists.
	[[nodiscard]] std::string Text(uint64_t frames, bool gives, uint64_t lists = 0) {
		std::string text;
		char        line[320];
		const auto  per = static_cast<double>(std::max<uint64_t>(frames, 1));
		std::snprintf(line, sizeof(line),
		              "  CARD_CLOCK %s: stamps per frame %.2f, of compute queues %.2f, corrected later %.2f, not as "
		              "they were gone %llu | %s guest compute lists %.3f ms\n",
		              gives ? "given to the game" : "only measured", static_cast<double>(m_stamps) / per,
		              static_cast<double>(m_on_compute) / per, static_cast<double>(m_corrected) / per,
		              static_cast<unsigned long long>(m_refused),
		              CountsComputeLists ? "of that" : "left out:",
		              static_cast<double>(lists) / TicksPerMs / per);
		text += line;
		for (const auto& [address, pair]: m_pairs) {
			const auto ms = [&, count = static_cast<double>(pair.count)](int64_t ticks) {
				return static_cast<double>(ticks) / TicksPerMs / count;
			};
			std::snprintf(line, sizeof(line),
			              "    0x%010llx, %.2f per frame, ms: clock while recording %.3f, card time at once %.3f, "
			              "corrected %.3f, measured %.3f\n",
			              static_cast<unsigned long long>(address), static_cast<double>(pair.count) / per,
			              ms(pair.recorded), ms(pair.at_once), ms(pair.corrected), ms(pair.measured));
			text += line;
			for (size_t level = 0; level < pair.sizes.size(); ++level) {
				constexpr std::array<const char*, 3> names {"full", "half", "quarter"};
				const auto& sized = pair.sizes[level];
				if (sized.count == 0) {
					continue;
				}
				const auto of = static_cast<double>(sized.count) * TicksPerMs;
				std::snprintf(line, sizeof(line),
				              "      particles at %s size, last %.0fx%.0f, %.2f per frame, ms: measured %.3f, given %.3f "
				              "| true %u, capped %u, raised to stay %u, none to go up %u | budget %.1f\n",
				              names[level], static_cast<double>(sized.last.width), static_cast<double>(sized.last.height),
				              static_cast<double>(sized.count) / per, static_cast<double>(sized.measured) / of,
				              static_cast<double>(sized.given) / of, sized.count - sized.capped - sized.raised - sized.none,
				              sized.capped, sized.raised, sized.none, m_budget * 1000.0 / 60.0);
				text += line;
			}
		}
		if (m_passes != 0) {
			std::snprintf(line, sizeof(line),
			              "    particles: %u passes, without smoke and so with true times %u | size compared with the "
			              "game's own %u, another one %u | full size taken as %.0f wide\n",
			              m_passes, m_without_smoke, m_compared, m_differs, static_cast<double>(m_full_width));
			text += line;
		}
		m_pairs.clear();
		m_stamps = m_on_compute = m_corrected = m_refused = 0;
		m_passes = m_without_smoke = m_compared = m_differs = 0;
		return text;
	}

private:
	static constexpr double TicksPerMs  = 1e5;
	static constexpr size_t MaxStamps   = 256; // Of a frame; a loading game may end none.
	static constexpr size_t MaxFrames   = 8;   // That the card is not done with, or whose stamps it did not get.
	static constexpr size_t MaxKept     = 4096;
	static constexpr size_t MaxPairs    = 32; // In the statistics.
	static constexpr uint64_t PairBytes = 32; // From a begin to its end. The slots are twice as large, and aligned.
	static constexpr double   Frame60   = TicksPerMs * 1000.0 / 60.0;
	// Of the budget. The game goes down with less than 0.05 left, and a frame differs from the next by 1 to 3 ms.
	static constexpr double RoomForLarger = 0.15;

	struct Stamped {
		uint64_t                address = 0;
		uint32_t                time    = 0; // How many of its frame have the same address before it.
		uint64_t                now     = 0;
		uint64_t                at_once = 0;
		uint64_t                value   = 0; // Stored now.
		std::optional<uint64_t> worked;
		bool                    counted = false;
		int                     level   = -1; // Of the particles, if it ends their pass and that had smoke.
		Size                    size;         // Of the smoke, then.
	};
	struct Frame {
		uint64_t             first = 0; // Number of its first stamp. A frame has one at least.
		std::vector<Stamped> stamps;
		bool                 ended   = false;
		bool                 changed = false; // Measured since the last corrections.
	};
	struct Pair {
		uint64_t count    = 0;
		int64_t  recorded = 0, at_once = 0, corrected = 0, measured = 0;
		struct Sized {
			uint32_t count = 0, capped = 0, raised = 0, none = 0;
			int64_t  measured = 0, given = 0;
			Size     last;
		};
		std::array<Sized, 3> sizes; // Of the particles.
	};

	uint64_t Next(uint64_t address, uint64_t now, uint64_t& number, bool limits, int game_level) {
		if (m_frames.empty() || m_frames.back().ended || m_frames.back().stamps.size() == MaxStamps) {
			if (!std::exchange(m_had_smoke, false)) {
				m_held = m_run = 0;
			}
			// Starts so early that the frame's last stamp comes out at about the time it is stored.
			const auto begin = std::max(m_last, now - std::min(m_span, now));
			m_frames.push_back({.first = m_next});
			if (m_frames.size() > MaxFrames) {
				m_frames.pop_front();
			}
			return Add(address, 0, std::min(begin, now), now, number);
		}
		const auto& stamps = m_frames.back().stamps;
		const auto& last   = stamps.back();
		const auto  time   = static_cast<uint32_t>(std::ranges::count(stamps, address, &Stamped::address));
		const auto  known  = m_offsets.find({address, time});
		// Without a measured time, as much later as it was read later.
		auto       value = known != m_offsets.end() ? stamps.front().value + known->second
		                                            : last.value + (now - std::min(last.now, now));
		value            = std::max(value, last.value);
		// The pair of stamps around it, if this ends a pass within one.
		const auto* around = limits && (address & PairBytes) != 0 && last.address == address - PairBytes
		                         ? Around(stamps)
		                         : nullptr;
		if (around != nullptr) {
			m_passes++;
			if (m_smoke.width <= 0.0f) {
				around = nullptr; // Nothing tells the size, so the time is the true one.
				m_without_smoke++;
			}
		}
		if (around != nullptr) {
			m_had_smoke = true;
			NoteLevel();
			if (game_level >= 0) [[unlikely]] {
				m_compared++;
				m_differs += game_level != m_level ? 1 : 0;
			}
			const auto given = Given(m_level, value - last.value, FrameWork(stamps, *around));
			m_held           = m_level == LowestLevel && given != value - last.value ? m_held + 1 : 0;
			value            = last.value + given;
		}
		value = Add(address, time, std::min(value, std::max(now, last.value)), now, number);
		if (around != nullptr) {
			m_frames.back().stamps.back().level = m_level;
			m_frames.back().stamps.back().size  = m_smoke;
		}
		return value;
	}

	// The begin of a pair that is still open where the last of these stamps begins another one, or null.
	static const Stamped* Around(std::span<const Stamped> stamps) {
		for (const auto& begin: stamps.first(stamps.size() - 1u)) {
			if ((begin.address & PairBytes) == 0 &&
			    std::ranges::find(stamps, begin.address + PairBytes, &Stamped::address) == stamps.end()) {
				return &begin;
			}
		}
		return nullptr;
	}

	// The time of the pair that begins there. Until it is measured what the game finds in memory, which can be
	// that of an earlier frame: the size has to fit to the time beside which it is read.
	[[nodiscard]] uint64_t FrameWork(std::span<const Stamped> stamps, const Stamped& begin) const {
		const auto end = std::ranges::find(stamps, begin.address + PairBytes, &Stamped::address);
		if (end != stamps.end()) {
			return begin.worked && end->worked ? *end->worked - *begin.worked : end->value - begin.value;
		}
		const auto known  = m_offsets.find({begin.address + PairBytes, 0u});
		const auto offset = begin.value - stamps.front().value;
		return known != m_offsets.end() ? known->second - std::min(known->second, offset) : 0;
	}

	// By the width of this frame's smoke. Full size is the widest it ever had; the dynamic resolution and the
	// modes of the game make that up to a third smaller.
	// shortcut: a full size below two thirds of an earlier one passes for half, take the game's own level then.
	void NoteLevel() {
		m_full_width      = std::max(m_full_width, m_smoke.width);
		const int  level  = m_smoke.width * 1.5f > m_full_width ? 0 : m_smoke.width * 3.0f > m_full_width ? 1 : 2;
		const auto before = std::exchange(m_level, level);
		m_run++;
		// A step that Given should have kept the game from: its mode has another budget than thought. Unless it
		// comes from the true time of a frame without smoke, which the game reads two frames later.
		if (before == LowestLevel && m_level > LowestLevel && m_run > 4) {
			m_budget = std::max(m_budget - 0.5, 1.0);
		} else if (before == LowestLevel && m_level < LowestLevel && m_held >= 3) {
			m_budget = std::min(m_budget + 0.5, 2.0);
		}
	}

	// The time to give for the pass, which needed `time`, in a frame that needed `frame`. The game's rule, with
	// a budget of 1, 1.5 or 2 frames of 60 Hz: smaller from a tenth of the budget on while less than a twentieth
	// is left; larger below a quarter of what is left, or a fiftieth of the budget. This is right between the two,
	// unless the pass is so cheap that it may be larger. A level that should not be gets no time, so it goes up.
	// The game's rule goes up also where the next size brings it down again, and then swings between the two. So
	// it stays unless the larger size, with four times the pixels, leaves some room or can never bring it down.
	[[nodiscard]] uint64_t Given(int level, uint64_t time, uint64_t frame) const {
		if (level != LowestLevel) {
			return level > LowestLevel ? 0 : time;
		}
		const auto budget = m_budget * Frame60;
		const auto left   = std::max(budget - static_cast<double>(frame), 0.0);
		const auto needs  = static_cast<double>(time);
		const auto larger = std::max(budget * 0.02, left / 4.0) + budget * 0.001; // Just not below.
		const bool swings = needs * 4.0 >= budget * 0.1 && left - needs * 3.0 < budget * RoomForLarger;
		const auto given  = swings ? std::max(needs, larger) : needs;
		return static_cast<uint64_t>(std::min(given, std::max(budget * 0.099, larger)));
	}

	uint64_t Add(uint64_t address, uint32_t time, uint64_t value, uint64_t now, uint64_t& number) {
		if (m_newest.size() > MaxKept || m_offsets.size() > MaxKept) [[unlikely]] {
			m_newest.clear();
			m_offsets.clear();
		}
		number = m_next++;
		m_frames.back().stamps.push_back({.address = address, .time = time, .now = now, .at_once = value, .value = value});
		m_newest[address].first = number;
		m_last                  = value;
		m_stamps++;
		return value;
	}

	// begin: the new value of the frame's first stamp.
	void Correct(Frame& frame, uint64_t begin, uint64_t now, std::vector<Correction>& corrections) {
		const auto worked = frame.stamps.front().worked;
		uint64_t   frame_work = 0;
		if (const auto pass = std::ranges::find_if(frame.stamps, [](const Stamped& stamp) { return stamp.level >= 0; });
		    pass != frame.stamps.end()) {
			if (const auto* around = Around({frame.stamps.begin(), pass})) {
				frame_work = FrameWork(frame.stamps, *around);
			}
		}
		uint64_t   last   = begin;
		uint64_t   before = frame.stamps.front().value; // Of the stamp before, until this call.
		for (size_t i = 0; i < frame.stamps.size(); ++i) {
			auto& stamp = frame.stamps[i];
			// Those the card has not reached keep their distance.
			auto value = last + (stamp.value - before);
			before     = stamp.value;
			if (worked && stamp.worked) {
				const auto offset                       = *stamp.worked - *worked;
				m_offsets[{stamp.address, stamp.time}] = offset;
				value                                   = begin + offset;
				if (stamp.level >= LowestLevel && i != 0 && value > last) {
					value = last + Given(stamp.level, value - last, frame_work);
				}
			}
			value = std::max(std::min(value, now), last);
			last  = value;
			if (value != stamp.value) {
				if (m_newest[stamp.address].first == frame.first + i) {
					corrections.push_back({stamp.address, stamp.value, value});
					m_corrected++;
				}
				stamp.value = value;
			}
			if (worked && stamp.worked && !std::exchange(stamp.counted, true)) {
				Count(stamp);
			}
		}
	}

	void Count(const Stamped& stamp) {
		m_newest[stamp.address].second = stamp;
		const auto begin               = m_newest.find(stamp.address - PairBytes);
		if (begin == m_newest.end() || !begin->second.second.worked ||
		    (m_pairs.size() == MaxPairs && !m_pairs.contains(stamp.address - PairBytes))) {
			return;
		}
		const auto& from = begin->second.second;
		const auto  since = [](uint64_t to, uint64_t before) { return static_cast<int64_t>(to - before); };
		auto&       pair  = m_pairs[stamp.address - PairBytes];
		pair.count++;
		pair.recorded += since(stamp.now, from.now);
		pair.at_once += since(stamp.at_once, from.at_once);
		pair.corrected += since(stamp.value, from.value);
		pair.measured += since(*stamp.worked, *from.worked);
		if (stamp.level >= 0) {
			auto&          sized    = pair.sizes[static_cast<size_t>(stamp.level)];
			const auto     measured = since(*stamp.worked, *from.worked), given = since(stamp.value, from.value);
			constexpr auto Rounding = static_cast<int64_t>(TicksPerMs / 100);
			sized.count++;
			sized.measured += measured;
			sized.given += given;
			sized.last = stamp.size;
			if (stamp.level > LowestLevel) {
				sized.none++;
			} else {
				sized.capped += given < measured - Rounding ? 1 : 0;
				sized.raised += given > measured + Rounding ? 1 : 0;
			}
		}
	}

	std::deque<Frame> m_frames;
	uint64_t          m_next = 0;
	uint64_t          m_last = 0; // The newest value given.
	uint64_t          m_span = 0; // From the first to the last stamp of the longest frame lately.
	// Of the pass within the frame, see NoteLevel.
	Size     m_smoke;              // Of this frame's last draw of it.
	float    m_full_width = 0;
	int      m_level      = 0;     // In the last frame with smoke.
	int      m_held       = 0;     // Passes in a row that got less than their time to stay at LowestLevel.
	uint32_t m_run        = 0;     // Frames in a row with smoke.
	bool     m_had_smoke  = false; // In this frame.
	double   m_budget     = 2;     // Of the game's mode, in frames of 60 Hz.
	// The time from the first stamp of a frame, by address and place among those of the same address.
	std::map<std::pair<uint64_t, uint32_t>, uint64_t> m_offsets;
	// Per address the number of the newest stamp, and the last one that was measured.
	std::unordered_map<uint64_t, std::pair<uint64_t, Stamped>> m_newest;

	std::map<uint64_t, Pair> m_pairs; // By the address of the first.
	uint64_t                 m_stamps = 0, m_on_compute = 0, m_corrected = 0, m_refused = 0;
	uint32_t                 m_passes = 0, m_without_smoke = 0, m_compared = 0, m_differs = 0; // Of the particles.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CARDCLOCK_H_
