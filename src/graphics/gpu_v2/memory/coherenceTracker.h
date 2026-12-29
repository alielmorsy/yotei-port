#pragma once

#include "graphics/gpu_v2/public/types.h"

#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Kyty::GpuV2 {

struct WriteRecord {
	uint64_t   writer_seq = 0;
	GuestRange range; // The piece of the write that was asked for, once a CPU store has split it.
	uint64_t   mapping_gen = 0;
	uint64_t   backing_gen = 0;
	QueueKind  queue       = QueueKind::Graphics;
	uint64_t   tick        = 0;
	WriteState state       = WriteState::Prepared;
};

// Which bytes of guest memory the GPU wrote, and how far each of these writes got.
//
// A write with a higher writer_seq is the later one in guest order. A write is "unresolved" from
// CommitWrite until its bytes are in guest memory (MarkCpuVisible), or until something newer
// replaced them.
//
// Every method takes the one internal mutex and calls nothing outside, so it is safe under any
// other lock.
class CoherenceTracker {
public:
	// Returns 0 for an empty range or one that wraps around. Otherwise a new writer_seq, starting
	// at 1.
	uint64_t RegisterPreparedWrite(GuestRange range, uint64_t mapping_gen, uint64_t backing_gen);
	// Drops a prepared write whose command is never issued.
	bool DiscardPrepared(uint64_t writer_seq);
	// Call this before the guest can observe anything ordered after the write. From here on queries
	// see it.
	bool CommitWrite(uint64_t writer_seq);
	// Completes the write at once when AdvanceCompleted already passed `tick`.
	bool MarkSubmitted(uint64_t writer_seq, QueueKind queue, uint64_t tick);
	void AdvanceCompleted(QueueKind queue, uint64_t completed_tick);
	// The bytes of OwnedRanges(writer_seq) are in guest memory. Also drops what older writes had
	// there. False before completion, and for a write that is gone because newer bytes replaced it.
	bool MarkCpuVisible(uint64_t writer_seq);
	// Forgets CpuVisible writes. A Completed one becomes Retired, but stays known (and its pages
	// unsafe): only the device has its bytes. It goes with MarkCpuVisible, a newer write, a CPU
	// store or an unmap.
	void RetireUpTo(QueueKind queue, uint64_t retired_tick);

	// The newest write in `range`, if it alone covers all of it. Without a value either no write is
	// known there, or several have to be put together: ask IsPageSafeToExpose which one it is.
	std::optional<WriteRecord> LatestWriteCovering(GuestRange range,
	                                               uint64_t   current_mapping_gen) const;
	// The bytes for which this write is still the newest one. A readback must copy only these to
	// the guest.
	std::vector<GuestRange> OwnedRanges(uint64_t writer_seq) const;
	// Whether a write of any queue is committed or submitted there, but not completed.
	bool HasPendingGpuWrite(GuestRange range, uint64_t current_mapping_gen) const;
	// Whether no byte of the page is unresolved. Works for any range, not only for pages.
	bool IsPageSafeToExpose(uint64_t page_base, uint64_t page_size,
	                        uint64_t current_mapping_gen) const;

	// The CPU's bytes replace those of all writes committed so far. Prepared ones come later, and
	// stay.
	void HandleCpuWrite(GuestRange range, uint64_t mapping_gen);
	void HandleUnmap(GuestRange range);

private:
	struct Write {
		GuestRange range; // As registered.
		uint64_t   mapping_gen = 0;
		uint64_t   backing_gen = 0;
		uint64_t   tick        = 0;
		uint32_t   pieces      = 1;
		QueueKind  queue       = QueueKind::Graphics;
		WriteState state       = WriteState::Prepared;
	};
	struct Queue {
		uint64_t                                completed = 0;
		std::set<std::pair<uint64_t, uint64_t>> submitted; // Tick and writer_seq.
		std::set<std::pair<uint64_t, uint64_t>> finished;  // Completed or CpuVisible.
	};
	using PieceMap =
	    std::map<std::pair<uint64_t, uint64_t>, uint64_t>; // Address and writer_seq to size.

	static constexpr size_t QUEUES = 3;

	template <typename Fn>
	void ForEachPiece(GuestRange range, Fn&& fn) const;
	template <typename Pred>
	void                    Trim(GuestRange range, Pred&& pred);
	void                    AddPiece(uint64_t address, uint64_t size, uint64_t writer_seq);
	void                    Erase(uint64_t writer_seq);
	std::vector<GuestRange> PiecesOf(uint64_t writer_seq, GuestRange range) const;

	mutable std::mutex                  m_mutex;
	std::unordered_map<uint64_t, Write> m_writes;
	PieceMap                            m_pieces;
	uint64_t                            m_largest_piece = 0;
	uint64_t                            m_next_seq      = 1;
	std::array<Queue, QUEUES>           m_queues;
};

} // namespace Kyty::GpuV2
