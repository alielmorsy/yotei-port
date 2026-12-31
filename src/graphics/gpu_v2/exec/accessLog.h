#pragma once

#include "graphics/gpu_v2/exec/intervalMap.h"
#include "graphics/gpu_v2/public/types.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace Kyty::GpuV2 {

struct Access {
	uint64_t tick  = 0;
	uint64_t epoch = 0; // 0: there was none.
};

// The buffer ranges that one queue read, or that it wrote. Commands arrive in order, so neither ticks nor
// epochs ever get smaller, and a higher epoch never has a lower tick.
//
// Most questions end at a table of the last epoch in each page, which may say "maybe" but never misses an
// access. Only then the ranges themselves are sorted and searched. Not thread-safe.
class AccessLog final {
public:
	AccessLog(): m_all(PAGES), m_large(PAGES), m_words(WORDS) {}

	void Add(GuestRange range, Access access) {
		if (range.Empty()) {
			return;
		}
		m_last = access.epoch;
		if (!m_new.empty() && m_new.back().range == range) {
			m_new.back().access = access;
		} else {
			m_new.push_back({range, access});
		}
		const uint64_t end = range.address + range.size - 1;
		if (end / PAGE - range.address / PAGE >= PAGES) [[unlikely]] {
			m_huge = access.epoch;
			return;
		}
		Stamp(m_all, range.address / PAGE, end / PAGE, access.epoch);
		if (range.size <= SMALL) {
			Stamp(m_words, range.address / WORD, end / WORD, access.epoch);
		} else {
			Stamp(m_large, range.address / PAGE, end / PAGE, access.epoch);
		}
	}

	// The latest access to any byte of the range, if its epoch is above `floor`. Else one of epoch 0.
	Access Latest(GuestRange range, uint64_t floor) {
		if (m_last <= floor || range.Empty() || !MayHave(range, floor)) [[likely]] {
			return {};
		}
		for (const auto& entry: m_new) {
			m_ranges.Set(entry.range, entry.access);
		}
		m_new.clear();
		Access latest;
		m_ranges.ForEach(range, [&](const GuestRange&, const Access& access) {
			if (access.epoch > latest.epoch) {
				latest = access;
			}
		});
		return latest.epoch > floor ? latest : Access {};
	}

	// Drops accesses up to this tick.
	void Forget(uint64_t tick) {
		const auto old = [&](const Entry& entry) { return entry.access.tick <= tick; };
		m_new.erase(m_new.begin(), std::ranges::partition_point(m_new, old));
		m_ranges.RemoveValues([&](const Access& access) { return access.tick <= tick; });
	}

private:
	static constexpr uint64_t PAGE  = 4096;
	static constexpr uint64_t PAGES = 4096; // Of a table, as the next one. Powers of two.
	static constexpr uint64_t WORD  = 16;
	static constexpr uint64_t WORDS = 16384;
	static constexpr uint64_t SMALL = 256; // Ranges up to this size are told apart within a page.

	struct Entry {
		GuestRange range;
		Access     access;
	};
	using Table = std::vector<uint64_t>;

	// Neighbours stay neighbours, but buffers at round addresses do not all begin at the same place.
	static size_t Place(const Table& table, uint64_t i) {
		return (i + i / table.size() * 1237) & (table.size() - 1);
	}
	static void Stamp(Table& table, uint64_t first, uint64_t last, uint64_t epoch) {
		for (uint64_t i = first; i <= last; ++i) {
			table[Place(table, i)] = epoch;
		}
	}
	static bool Above(const Table& table, uint64_t first, uint64_t last, uint64_t floor) {
		for (uint64_t i = first; i <= last; ++i) {
			if (table[Place(table, i)] > floor) {
				return true;
			}
		}
		return false;
	}
	bool MayHave(GuestRange range, uint64_t floor) const {
		const uint64_t end   = range.address + range.size - 1;
		const uint64_t first = range.address / PAGE;
		const uint64_t last  = end / PAGE;
		if (m_huge > floor || last - first >= PAGES) [[unlikely]] {
			return true;
		}
		if (!Above(m_all, first, last, floor)) {
			return false;
		}
		return range.size > SMALL || Above(m_large, first, last, floor) ||
		       Above(m_words, range.address / WORD, end / WORD, floor);
	}

	Table               m_all;   // By page: any range.
	Table               m_large; // By page: ranges above SMALL.
	Table               m_words; // By 16 bytes: the others.
	uint64_t            m_huge = 0;
	uint64_t            m_last = 0;
	std::vector<Entry>  m_new; // Not in m_ranges yet, in order.
	IntervalMap<Access> m_ranges;
};

} // namespace Kyty::GpuV2
