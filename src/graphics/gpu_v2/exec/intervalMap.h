#pragma once

#include "graphics/gpu_v2/public/types.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <utility>

namespace Kyty::GpuV2 {

// A value for every byte of the ranges that were set. Ranges must not reach the top of the address
// space. Not thread-safe.
template <typename T>
class IntervalMap final {
public:
	void Set(GuestRange range, const T& value) {
		if (range.Empty()) {
			return;
		}
		const auto same = m_map.find(range.address);
		if (same != m_map.end() && same->second.end == range.address + range.size) {
			same->second.value = value;
			return;
		}
		Erase(range);
		m_map.emplace(range.address, Entry {range.address + range.size, value});
	}

	void Erase(GuestRange range) {
		EraseIf(range, [](const T&) { return true; });
	}

	// Erases the bytes of range whose value satisfies the predicate.
	template <typename Predicate>
	void EraseIf(GuestRange range, Predicate&& predicate) {
		if (range.Empty()) {
			return;
		}
		const uint64_t begin = range.address;
		const uint64_t end   = range.address + range.size;
		for (auto it = First(begin); it != m_map.end() && it->first < end;) {
			if (!predicate(std::as_const(it->second.value))) {
				++it;
				continue;
			}
			const uint64_t entry_begin = it->first;
			const Entry    entry       = it->second;
			it                         = m_map.erase(it);
			if (entry_begin < begin) {
				m_map.emplace_hint(it, entry_begin, Entry {begin, entry.value});
			}
			if (entry.end > end) {
				it = m_map.emplace_hint(it, end, Entry {entry.end, entry.value});
				break;
			}
		}
	}

	// Calls fn(GuestRange piece, const T& value) in address order, with pieces cut to range.
	template <typename Fn>
	void ForEach(GuestRange range, Fn&& fn) const {
		if (range.Empty()) {
			return;
		}
		const uint64_t end = range.address + range.size;
		for (auto it = First(range.address); it != m_map.end() && it->first < end; ++it) {
			const uint64_t from = std::max(it->first, range.address);
			fn(GuestRange {from, std::min(it->second.end, end) - from}, it->second.value);
		}
	}

	// The first piece that ForEach would give.
	[[nodiscard]] std::optional<std::pair<GuestRange, T>> FirstPiece(GuestRange range) const {
		if (!Overlaps(range)) {
			return std::nullopt;
		}
		const auto     it   = First(range.address);
		const uint64_t from = std::max(it->first, range.address);
		const uint64_t end  = std::min(it->second.end, range.address + range.size);
		return std::pair {GuestRange {from, end - from}, it->second.value};
	}

	[[nodiscard]] bool Overlaps(GuestRange range) const {
		if (range.Empty()) {
			return false;
		}
		const auto it = First(range.address);
		return it != m_map.end() && it->first < range.address + range.size;
	}

	template <typename Predicate>
	void RemoveValues(Predicate&& predicate) {
		std::erase_if(m_map, [&](const auto& entry) { return predicate(entry.second.value); });
	}

	void                 Clear() { m_map.clear(); }
	[[nodiscard]] bool   Empty() const { return m_map.empty(); }
	[[nodiscard]] size_t Size() const { return m_map.size(); }

private:
	struct Entry {
		uint64_t end = 0;
		T        value {};
	};
	using Map = std::map<uint64_t, Entry>;

	// The first entry that ends after address.
	static auto FirstIn(auto& map, uint64_t address) {
		auto it = map.upper_bound(address);
		if (it != map.begin()) {
			const auto before = std::prev(it);
			if (before->second.end > address) {
				return before;
			}
		}
		return it;
	}
	auto First(uint64_t address) { return FirstIn(m_map, address); }
	auto First(uint64_t address) const { return FirstIn(m_map, address); }

	Map m_map;
};

} // namespace Kyty::GpuV2
