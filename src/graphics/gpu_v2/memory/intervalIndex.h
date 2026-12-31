#pragma once

#include "graphics/gpu_v2/public/types.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <map>
#include <type_traits>
#include <utility>

namespace Kyty::GpuV2 {

// Intervals that may overlap, each with an id and a value, for the question which of them touch a range. There
// is a map for each power of two in size. So a lookup only begins as far back as the sizes of that map
// reach, and a render target of 16 MiB costs those beside it one more search, not a walk over all that lies
// between. Not thread-safe.
template <typename T>
class IntervalIndex final {
public:
	enum class Next : uint8_t { Continue, Erase, Stop };

	// The range is not empty and does not wrap around. Replaces the value of the same range and id.
	void Set(GuestRange range, uint64_t id, T value = {}) {
		const auto index = ClassOf(range.size);
		m_maps[index].insert_or_assign({range.address, id}, Entry {range.size, std::move(value)});
		m_classes |= uint64_t {1} << index;
	}
	// `range` as it was set.
	void Erase(GuestRange range, uint64_t id) {
		const auto index = ClassOf(range.size);
		m_maps[index].erase({range.address, id});
		if (m_maps[index].empty()) {
			m_classes &= ~(uint64_t {1} << index);
		}
	}

	// Calls fn(GuestRange, uint64_t id, T&) -> Next for all that overlap the range, by address only among those of
	// one map. Returns how many entries it looked at.
	template <typename Fn>
	size_t Visit(GuestRange range, Fn&& fn) {
		return VisitIn(*this, range, fn);
	}
	// Likewise, but fn cannot erase.
	template <typename Fn>
	size_t Visit(GuestRange range, Fn&& fn) const {
		return VisitIn(*this, range, fn);
	}

	[[nodiscard]] bool   Empty() const { return m_classes == 0; }
	[[nodiscard]] size_t Size() const {
		size_t size = 0;
		for (const auto& map: m_maps) {
			size += map.size();
		}
		return size;
	}

private:
	struct Entry {
		uint64_t size = 0;
		T        value {};
	};
	using Map = std::map<std::pair<uint64_t, uint64_t>, Entry>; // By address and id.

	static size_t ClassOf(uint64_t size) { return static_cast<size_t>(std::bit_width(size)) - 1; }

	template <typename Self, typename Fn>
	static size_t VisitIn(Self& self, GuestRange range, Fn& fn) {
		if (range.Empty()) {
			return 0;
		}
		const uint64_t end    = range.size > UINT64_MAX - range.address ? UINT64_MAX : range.address + range.size;
		size_t         looked = 0;
		for (uint64_t left = self.m_classes; left != 0; left &= left - 1) {
			const auto     index   = static_cast<size_t>(std::countr_zero(left));
			auto&          map     = self.m_maps[index];
			const uint64_t largest = UINT64_MAX >> (63 - index);
			const uint64_t first   = range.address >= largest ? range.address - largest + 1 : 0;
			for (auto it = map.lower_bound({first, 0}); it != map.end() && it->first.first < end;) {
				looked++;
				const auto [address, id] = it->first;
				if (address + it->second.size <= range.address) {
					++it;
					continue;
				}
				const Next next = fn(GuestRange {address, it->second.size}, id, it->second.value);
				if (next == Next::Stop) {
					return looked;
				}
				if constexpr (!std::is_const_v<Self>) {
					if (next == Next::Erase) {
						it = map.erase(it);
						continue;
					}
				}
				++it;
			}
			if constexpr (!std::is_const_v<Self>) {
				if (map.empty()) {
					self.m_classes &= ~(uint64_t {1} << index);
				}
			}
		}
		return looked;
	}

	uint64_t            m_classes = 0; // The maps that are not empty.
	std::array<Map, 64> m_maps;
};

} // namespace Kyty::GpuV2
