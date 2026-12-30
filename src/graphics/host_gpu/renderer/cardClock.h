#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CARDCLOCK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CARDCLOCK_H_

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// The time stamps that the guest lets its graphics queue write at the end of the pipe, all in ticks of its
// 100 MHz clock. The console writes the time at which the card gets there. Here a stamp is stored when the
// command thread reads its packet, long before, so it gets
//   the frame's first stamp + the time the card worked from there to this address when it last did.
// Once the card has done this frame too, the stamps still in memory are corrected by what it needed. Stamps of
// one frame are never before each other nor after the clock, and no frame begins before the last one's end.
// All on the GPU thread, which also stores the stamps. See research/gpu-model-1229/design/CLOCK.md.
class CardClock {
public:
	struct Correction {
		uint64_t address = 0;
		uint64_t stored  = 0; // What has to be there still.
		uint64_t value   = 0;
	};

	// The value for a stamp that the command thread reached at `now`. number: for Measured.
	[[nodiscard]] uint64_t Stamp(uint64_t address, uint64_t now, uint64_t& number) {
		if (m_frames.empty() || m_frames.back().ended || m_frames.back().stamps.size() == MaxStamps) {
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
		const auto value = known != m_offsets.end() ? stamps.front().value + known->second
		                                            : last.value + (now - std::min(last.now, now));
		return Add(address, time, std::min(std::max(value, last.value), std::max(now, last.value)), now, number);
	}

	// Between the stamps of two frames.
	void EndFrame() {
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
		for (size_t i = 0; i < m_frames.size(); ++i) {
			if (std::exchange(m_frames[i].changed, false)) {
				const bool newest = i + 1 == m_frames.size();
				Correct(m_frames[i], newest ? std::max(now, m_last) : m_frames[i + 1].stamps.front().value,
				        corrections);
				if (newest) {
					m_last = m_frames[i].stamps.back().value;
				}
			}
		}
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
	[[nodiscard]] std::string Text(uint64_t frames, bool gives) {
		std::string text;
		char        line[320];
		const auto  per = static_cast<double>(std::max<uint64_t>(frames, 1));
		std::snprintf(line, sizeof(line),
		              "  CARD_CLOCK %s: stamps per frame %.2f, of compute queues %.2f, corrected later %.2f, not as "
		              "they were gone %llu\n",
		              gives ? "given to the game" : "only measured", static_cast<double>(m_stamps) / per,
		              static_cast<double>(m_on_compute) / per, static_cast<double>(m_corrected) / per,
		              static_cast<unsigned long long>(m_refused));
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
		}
		m_pairs.clear();
		m_stamps = m_on_compute = m_corrected = m_refused = 0;
		return text;
	}

private:
	static constexpr double TicksPerMs  = 1e5;
	static constexpr size_t MaxStamps   = 256; // Of a frame; a loading game may end none.
	static constexpr size_t MaxFrames   = 8;   // That the card is not done with, or whose stamps it did not get.
	static constexpr size_t MaxKept     = 4096;
	static constexpr size_t MaxPairs    = 32; // In the statistics.
	static constexpr uint64_t PairBytes = 32;

	struct Stamped {
		uint64_t                address = 0;
		uint32_t                time    = 0; // How many of its frame have the same address before it.
		uint64_t                now     = 0;
		uint64_t                at_once = 0;
		uint64_t                value   = 0; // Stored now.
		std::optional<uint64_t> worked;
		bool                    counted = false;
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
	};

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

	void Correct(Frame& frame, uint64_t latest, std::vector<Correction>& corrections) {
		auto& stamps = frame.stamps;
		if (!stamps.front().worked) {
			return;
		}
		auto before = stamps.front().value; // As it was before this call.
		for (size_t i = 0; i < stamps.size(); ++i) {
			auto& stamp = stamps[i];
			if (i != 0) {
				// Those the card has not reached keep their distance.
				auto value = stamps[i - 1].value + (stamp.value - before);
				before     = stamp.value;
				if (stamp.worked) {
					const auto offset                       = *stamp.worked - *stamps.front().worked;
					m_offsets[{stamp.address, stamp.time}] = offset;
					value                                   = stamps.front().value + offset;
				}
				value = std::max(std::min(value, latest), stamps[i - 1].value);
				if (value != stamp.value) {
					if (m_newest[stamp.address].first == frame.first + i) {
						corrections.push_back({stamp.address, stamp.value, value});
						m_corrected++;
					}
					stamp.value = value;
				}
			}
			if (stamp.worked && !std::exchange(stamp.counted, true)) {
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
	}

	std::deque<Frame> m_frames;
	uint64_t          m_next = 0;
	uint64_t          m_last = 0; // The newest value given.
	uint64_t          m_span = 0; // From the first to the last stamp of the longest frame lately.
	// The time from the first stamp of a frame, by address and place among those of the same address.
	std::map<std::pair<uint64_t, uint32_t>, uint64_t> m_offsets;
	// Per address the number of the newest stamp, and the last one that was measured.
	std::unordered_map<uint64_t, std::pair<uint64_t, Stamped>> m_newest;

	std::map<uint64_t, Pair> m_pairs; // By the address of the first.
	uint64_t                 m_stamps = 0, m_on_compute = 0, m_corrected = 0, m_refused = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CARDCLOCK_H_
