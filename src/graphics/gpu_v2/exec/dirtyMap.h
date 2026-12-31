#pragma once

#include "graphics/gpu_v2/exec/intervalMap.h"
#include "graphics/gpu_v2/public/types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace Kyty::GpuV2 {

// Guest bytes that the GPU's copy does not have. Commands are numbered in guest order, and a store counts for
// those after it only: the guest runs frames ahead, and what it stores for a later frame must not make the
// commands before it copy the bytes again and again. Not thread-safe.
class DirtySpans final {
public:
	// For the commands from `next_op` on, which is 0 for bytes that the GPU never had. An older store that no
	// command has copied yet stays due.
	void Mark(GuestRange range, uint64_t next_op) {
		m_kept.clear();
		m_spans.ForEach(range, [&](const GuestRange& piece, const Span& span) {
			if (span.first != next_op || span.last != next_op) {
				m_kept.emplace_back(piece, Span {std::min(span.first, next_op), std::max(span.last, next_op)});
			}
		});
		m_spans.Set(range, {next_op, next_op});
		SetKept();
	}
	// Appends what `op` has to copy first.
	void Collect(GuestRange range, uint64_t op, std::vector<GuestRange>& out) const {
		m_spans.ForEach(range, [&](const GuestRange& piece, const Span& span) {
			if (span.first <= op) {
				out.push_back(piece);
			}
		});
	}
	// `op` copied what Collect() gave it, as it is in guest memory now. That may lack the later stores.
	void Copied(GuestRange range, uint64_t op) {
		m_kept.clear();
		m_spans.ForEach(range, [&](const GuestRange& piece, const Span& span) {
			if (span.first <= op && span.last > op) {
				m_kept.emplace_back(piece, Span {span.last, span.last});
			}
		});
		m_spans.EraseIf(range, [&](const Span& span) { return span.first <= op; });
		SetKept();
	}
	// The first command that has to copy something of the range.
	[[nodiscard]] uint64_t FirstDue(GuestRange range) const {
		uint64_t first = UINT64_MAX;
		m_spans.ForEach(range, [&](const GuestRange&, const Span& span) { first = std::min(first, span.first); });
		return first;
	}
	[[nodiscard]] bool Empty() const { return m_spans.Empty(); }

private:
	struct Span {
		uint64_t first = 0; // The first command that needs the bytes,
		uint64_t last  = 0; // and the first one after the latest store.
	};
	void SetKept() {
		for (const auto& [piece, span]: m_kept) {
			m_spans.Set(piece, span);
		}
	}

	IntervalMap<Span>                        m_spans;
	std::vector<std::pair<GuestRange, Span>> m_kept; // Reused.
};

// DirtySpans of all buffers. Any thread may mark; the rest belongs to the one that records. It asks without
// a lock as long as nobody marked anything in the same 64 KiB.
class DirtyMap final {
public:
	void Mark(GuestRange range, uint64_t next_op) {
		std::scoped_lock lock {m_mutex};
		m_spans.Mark(range, next_op);
		Changed(range);
	}

	// A command is numbered after the stores before it, and the pipe that brings it here also brings those
	// marks, so none that matters is missed.
	[[nodiscard]] bool IsClean(GuestRange range, uint64_t op) {
		const uint64_t first = range.address / CHUNK;
		const uint64_t last  = (range.address + range.size - 1) / CHUNK;
		if (last - first >= MAX_CHUNKS) {
			std::scoped_lock lock {m_mutex};
			return m_spans.FirstDue(range) > op;
		}
		for (uint64_t chunk = first; chunk <= last; ++chunk) {
			auto&          known   = m_known[chunk % SLOTS];
			const uint64_t version = m_versions[chunk % SLOTS].load(std::memory_order_acquire);
			if (known.chunk != chunk || known.version != version) [[unlikely]] {
				std::scoped_lock lock {m_mutex};
				known = {chunk, version, m_spans.FirstDue({chunk * CHUNK, CHUNK})};
			}
			if (known.first_due <= op) [[unlikely]] {
				std::scoped_lock lock {m_mutex};
				return m_spans.FirstDue(range) > op;
			}
		}
		return true;
	}
	void Collect(GuestRange range, uint64_t op, std::vector<GuestRange>& out) const {
		std::scoped_lock lock {m_mutex};
		m_spans.Collect(range, op, out);
	}
	void Copied(GuestRange range, uint64_t op) {
		std::scoped_lock lock {m_mutex};
		m_spans.Copied(range, op);
		Changed(range);
	}

private:
	static constexpr uint64_t CHUNK      = 64 << 10;
	static constexpr uint64_t SLOTS      = 1024;
	static constexpr uint64_t MAX_CHUNKS = 64;

	struct Known {
		uint64_t chunk     = UINT64_MAX;
		uint64_t version   = 0;
		uint64_t first_due = 0;
	};
	void Changed(GuestRange range) {
		if (range.Empty()) {
			return;
		}
		const uint64_t first = range.address / CHUNK;
		const uint64_t last  = std::min((range.address + range.size - 1) / CHUNK, first + SLOTS - 1);
		for (uint64_t chunk = first; chunk <= last; ++chunk) {
			m_versions[chunk % SLOTS].fetch_add(1, std::memory_order_release);
		}
	}

	mutable std::mutex                       m_mutex;
	DirtySpans                               m_spans;
	std::array<std::atomic<uint64_t>, SLOTS> m_versions {};
	std::array<Known, SLOTS>                 m_known; // Of the recording thread.
};

} // namespace Kyty::GpuV2
