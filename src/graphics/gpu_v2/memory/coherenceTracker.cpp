#include "graphics/gpu_v2/memory/coherenceTracker.h"

#include <algorithm>

namespace Kyty::GpuV2 {

namespace {

uint64_t End(const GuestRange& range) {
	return range.size > UINT64_MAX - range.address ? UINT64_MAX : range.address + range.size;
}

// Its bytes are newer than those in guest memory.
bool IsUnresolved(WriteState state) {
	return state != WriteState::Prepared && state != WriteState::CpuVisible;
}

} // namespace

// shortcut: one huge write makes every lookup start further back, use an interval tree if that
// shows up.
template <typename Fn>
void CoherenceTracker::ForEachPiece(GuestRange range, Fn&& fn) const {
	if (range.size == 0) {
		return;
	}
	const uint64_t end   = End(range);
	const uint64_t first = range.address > m_largest_piece ? range.address - m_largest_piece : 0;
	for (auto it = m_pieces.lower_bound({first, 0}); it != m_pieces.end() && it->first.first < end;
	     ++it) {
		const auto& [address, seq] = it->first;
		if (address + it->second > range.address && !fn(GuestRange {address, it->second}, seq)) {
			return;
		}
	}
}

void CoherenceTracker::AddPiece(uint64_t address, uint64_t size, uint64_t writer_seq) {
	m_pieces.emplace(std::pair {address, writer_seq}, size);
	m_largest_piece = std::max(m_largest_piece, size);
}

std::vector<GuestRange> CoherenceTracker::PiecesOf(uint64_t writer_seq, GuestRange range) const {
	std::vector<GuestRange> pieces;
	ForEachPiece(range, [&](const GuestRange& piece, uint64_t seq) {
		if (seq == writer_seq) {
			pieces.push_back(piece);
		}
		return true;
	});
	return pieces;
}

void CoherenceTracker::Erase(uint64_t writer_seq) {
	const auto it = m_writes.find(writer_seq);
	if (it == m_writes.end()) {
		return;
	}
	const Write write = it->second;
	m_writes.erase(it);
	if (write.pieces != 0) {
		for (const auto& piece: PiecesOf(writer_seq, write.range)) {
			m_pieces.erase({piece.address, writer_seq});
		}
	}
	if (m_pieces.empty()) {
		m_largest_piece = 0;
	}
	auto& queue = m_queues[static_cast<size_t>(write.queue)];
	queue.submitted.erase({write.tick, writer_seq});
	queue.finished.erase({write.tick, writer_seq});
}

// Cuts `range` out of every write that `pred` picks, and drops those of which nothing is left.
template <typename Pred>
void CoherenceTracker::Trim(GuestRange range, Pred&& pred) {
	std::vector<std::pair<GuestRange, uint64_t>> hit;
	ForEachPiece(range, [&](const GuestRange& piece, uint64_t seq) {
		if (pred(seq, m_writes.find(seq)->second)) {
			hit.emplace_back(piece, seq);
		}
		return true;
	});
	const uint64_t end = End(range);
	for (const auto& [piece, seq]: hit) {
		auto& write = m_writes.find(seq)->second;
		m_pieces.erase({piece.address, seq});
		write.pieces--;
		if (piece.address < range.address) {
			AddPiece(piece.address, range.address - piece.address, seq);
			write.pieces++;
		}
		if (End(piece) > end) {
			AddPiece(end, End(piece) - end, seq);
			write.pieces++;
		}
		if (write.pieces == 0) {
			Erase(seq);
		}
	}
}

uint64_t CoherenceTracker::RegisterPreparedWrite(GuestRange range, uint64_t mapping_gen,
                                                 uint64_t backing_gen) {
	if (range.size == 0 || range.size > UINT64_MAX - range.address) [[unlikely]] {
		return 0;
	}
	std::scoped_lock lock {m_mutex};
	const uint64_t   seq = m_next_seq++;
	Write            write;
	write.range       = range;
	write.mapping_gen = mapping_gen;
	write.backing_gen = backing_gen;
	m_writes.emplace(seq, write);
	AddPiece(range.address, range.size, seq);
	return seq;
}

bool CoherenceTracker::DiscardPrepared(uint64_t writer_seq) {
	std::scoped_lock lock {m_mutex};
	const auto       it = m_writes.find(writer_seq);
	if (it == m_writes.end() || it->second.state != WriteState::Prepared) {
		return false;
	}
	Erase(writer_seq);
	return true;
}

bool CoherenceTracker::CommitWrite(uint64_t writer_seq) {
	std::scoped_lock lock {m_mutex};
	const auto       it = m_writes.find(writer_seq);
	if (it == m_writes.end() || it->second.state != WriteState::Prepared) [[unlikely]] {
		return false;
	}
	it->second.state = WriteState::Committed;
	// Keeps the retired writes that only the device has from piling up.
	const uint64_t mapping_gen = it->second.mapping_gen;
	for (const auto& piece: PiecesOf(writer_seq, it->second.range)) {
		Trim(piece, [&](uint64_t seq, const Write& write) {
			return seq < writer_seq && write.mapping_gen == mapping_gen &&
			       write.state == WriteState::Retired;
		});
	}
	return true;
}

bool CoherenceTracker::MarkSubmitted(uint64_t writer_seq, QueueKind queue, uint64_t tick) {
	if (static_cast<size_t>(queue) >= QUEUES) [[unlikely]] {
		return false;
	}
	std::scoped_lock lock {m_mutex};
	const auto       it = m_writes.find(writer_seq);
	if (it == m_writes.end() || it->second.state != WriteState::Committed) [[unlikely]] {
		return false;
	}
	auto&      lane  = m_queues[static_cast<size_t>(queue)];
	const bool done  = tick <= lane.completed;
	it->second.queue = queue;
	it->second.tick  = tick;
	it->second.state = done ? WriteState::Completed : WriteState::Submitted;
	(done ? lane.finished : lane.submitted).emplace(tick, writer_seq);
	return true;
}

void CoherenceTracker::AdvanceCompleted(QueueKind queue, uint64_t completed_tick) {
	if (static_cast<size_t>(queue) >= QUEUES) [[unlikely]] {
		return;
	}
	std::scoped_lock lock {m_mutex};
	auto&            lane = m_queues[static_cast<size_t>(queue)];
	lane.completed        = std::max(lane.completed, completed_tick);
	while (!lane.submitted.empty() && lane.submitted.begin()->first <= lane.completed) {
		auto node = lane.submitted.extract(lane.submitted.begin());
		m_writes.find(node.value().second)->second.state = WriteState::Completed;
		lane.finished.insert(std::move(node));
	}
}

bool CoherenceTracker::MarkCpuVisible(uint64_t writer_seq) {
	std::scoped_lock lock {m_mutex};
	const auto       it = m_writes.find(writer_seq);
	if (it == m_writes.end() ||
	    (it->second.state != WriteState::Completed && it->second.state != WriteState::Retired)) {
		return false;
	}
	const bool     retired     = it->second.state == WriteState::Retired;
	const uint64_t mapping_gen = it->second.mapping_gen;
	it->second.state           = WriteState::CpuVisible;
	for (const auto& piece: PiecesOf(writer_seq, it->second.range)) {
		Trim(piece, [&](uint64_t seq, const Write& write) {
			return seq < writer_seq && write.mapping_gen == mapping_gen &&
			       write.state != WriteState::Prepared;
		});
	}
	if (retired) {
		Erase(writer_seq);
	}
	return true;
}

void CoherenceTracker::RetireUpTo(QueueKind queue, uint64_t retired_tick) {
	if (static_cast<size_t>(queue) >= QUEUES) [[unlikely]] {
		return;
	}
	std::scoped_lock lock {m_mutex};
	auto&            finished = m_queues[static_cast<size_t>(queue)].finished;
	while (!finished.empty() && finished.begin()->first <= retired_tick) {
		const uint64_t seq = finished.begin()->second;
		finished.erase(finished.begin());
		auto& write = m_writes.find(seq)->second;
		if (write.state == WriteState::CpuVisible) {
			Erase(seq);
		} else {
			write.state = WriteState::Retired;
		}
	}
}

std::optional<WriteRecord>
CoherenceTracker::LatestWriteCovering(GuestRange range, uint64_t current_mapping_gen) const {
	std::scoped_lock lock {m_mutex};
	uint64_t         newest = 0;
	GuestRange       found;
	ForEachPiece(range, [&](const GuestRange& piece, uint64_t seq) {
		const auto& write = m_writes.find(seq)->second;
		if (seq > newest && write.mapping_gen == current_mapping_gen &&
		    write.state != WriteState::Prepared) {
			newest = seq;
			found  = piece;
		}
		return true;
	});
	if (newest == 0 || found.address > range.address || End(found) < End(range)) {
		return std::nullopt;
	}
	const auto& write = m_writes.find(newest)->second;
	WriteRecord record;
	record.writer_seq  = newest;
	record.range       = found;
	record.mapping_gen = write.mapping_gen;
	record.backing_gen = write.backing_gen;
	record.queue       = write.queue;
	record.tick        = write.tick;
	record.state       = write.state;
	return record;
}

std::vector<GuestRange> CoherenceTracker::OwnedRanges(uint64_t writer_seq) const {
	std::scoped_lock        lock {m_mutex};
	std::vector<GuestRange> own;
	const auto              it = m_writes.find(writer_seq);
	if (it == m_writes.end()) {
		return own;
	}
	std::vector<GuestRange> newer; // By address, as the pieces are.
	ForEachPiece(it->second.range, [&](const GuestRange& piece, uint64_t seq) {
		if (seq == writer_seq) {
			own.push_back(piece);
		} else if (seq > writer_seq) {
			const auto& write = m_writes.find(seq)->second;
			if (write.mapping_gen == it->second.mapping_gen &&
			    write.state != WriteState::Prepared) {
				newer.push_back(piece);
			}
		}
		return true;
	});
	std::vector<GuestRange> result;
	for (const auto& piece: own) {
		uint64_t begin = piece.address;
		for (const auto& cut: newer) {
			if (End(cut) <= begin || cut.address >= End(piece)) {
				continue;
			}
			if (cut.address > begin) {
				result.push_back(GuestRange {begin, cut.address - begin});
			}
			begin = End(cut);
		}
		if (begin < End(piece)) {
			result.push_back(GuestRange {begin, End(piece) - begin});
		}
	}
	return result;
}

bool CoherenceTracker::HasPendingGpuWrite(GuestRange range, uint64_t current_mapping_gen) const {
	std::scoped_lock lock {m_mutex};
	bool             pending = false;
	ForEachPiece(range, [&](const GuestRange&, uint64_t seq) {
		const auto& write = m_writes.find(seq)->second;
		pending = write.mapping_gen == current_mapping_gen &&
		          (write.state == WriteState::Committed || write.state == WriteState::Submitted);
		return !pending;
	});
	return pending;
}

bool CoherenceTracker::IsPageSafeToExpose(uint64_t page_base, uint64_t page_size,
                                          uint64_t current_mapping_gen) const {
	std::scoped_lock lock {m_mutex};
	bool             safe = true;
	ForEachPiece(GuestRange {page_base, page_size}, [&](const GuestRange&, uint64_t seq) {
		const auto& write = m_writes.find(seq)->second;
		safe              = write.mapping_gen != current_mapping_gen || !IsUnresolved(write.state);
		return safe;
	});
	return safe;
}

void CoherenceTracker::HandleCpuWrite(GuestRange range, uint64_t mapping_gen) {
	std::scoped_lock lock {m_mutex};
	Trim(range, [&](uint64_t, const Write& write) {
		return write.mapping_gen == mapping_gen && write.state != WriteState::Prepared;
	});
}

void CoherenceTracker::HandleUnmap(GuestRange range) {
	std::scoped_lock lock {m_mutex};
	Trim(range, [](uint64_t, const Write&) { return true; });
}

} // namespace Kyty::GpuV2
