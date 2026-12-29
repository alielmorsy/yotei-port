#pragma once

#include "graphics/gpu_v2/public/guestMemory.h"

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace Kyty::GpuV2 {

// The one place that decides which guest pages are closed, as both stages change them. Calls the guest
// memory only when a page really changes. Thread-safe.
class PageGuard final {
public:
	static constexpr uint64_t PAGE_BYTES = 4096;

	enum Bits : uint8_t { Open = 0, NoRead = 1, NoWrite = 2, Closed = NoRead | NoWrite };

	explicit PageGuard(IGuestMemory& memory): m_memory(memory) {}

	[[nodiscard]] static GuestRange WholePages(GuestRange range) {
		const uint64_t begin = range.address & ~(PAGE_BYTES - 1);
		const uint64_t end   = (range.address + range.size + PAGE_BYTES - 1) & ~(PAGE_BYTES - 1);
		return {begin, end - begin};
	}

	void Add(GuestRange range, Bits bits) { Change(range, bits, true); }
	void Set(GuestRange range, Bits bits) { Change(range, bits, false); }

	// The memory went away, and its protection with it.
	void Forget(GuestRange range) {
		const auto       pages = WholePages(range);
		std::scoped_lock lock {m_mutex};
		for (uint64_t page = pages.address; page < pages.address + pages.size; page += PAGE_BYTES) {
			m_bits.erase(page);
		}
	}

	// At the end: nobody would open these pages any more.
	void OpenAll() {
		std::scoped_lock lock {m_mutex};
		for (const auto& [page, bits]: m_bits) {
			if (bits != Open) {
				m_memory.UnprotectRange(page, PAGE_BYTES);
			}
		}
		m_bits.clear();
	}

private:
	void Change(GuestRange range, uint8_t bits, bool add) {
		if (range.Empty()) {
			return;
		}
		const auto       pages     = WholePages(range);
		const uint64_t   end       = pages.address + pages.size;
		uint64_t         run_begin = 0;
		uint64_t         run_end   = 0;
		uint8_t          run_bits  = 0;
		std::scoped_lock lock {m_mutex};
		const auto       finish_run = [&] {
			if (run_end != run_begin) {
				if (run_bits == Open) {
					m_memory.UnprotectRange(run_begin, run_end - run_begin);
				} else {
					m_memory.ProtectRange(run_begin, run_end - run_begin, (run_bits & NoRead) != 0,
					                      (run_bits & NoWrite) != 0);
				}
			}
		};
		for (uint64_t page = pages.address; page < end; page += PAGE_BYTES) {
			auto&      state = m_bits[page];
			const auto next  = static_cast<uint8_t>(add ? state | bits : bits);
			if (next == state) {
				continue;
			}
			state = next;
			if (run_end != page || run_bits != next || run_begin == run_end) {
				finish_run();
				run_begin = page;
				run_bits  = next;
			}
			run_end = page + PAGE_BYTES;
		}
		finish_run();
	}

	IGuestMemory&                         m_memory;
	std::mutex                            m_mutex;
	std::unordered_map<uint64_t, uint8_t> m_bits;
};

} // namespace Kyty::GpuV2
