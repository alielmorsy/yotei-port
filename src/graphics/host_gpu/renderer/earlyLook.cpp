#include "graphics/host_gpu/renderer/earlyLook.h"

#include "graphics/host_gpu/renderer/turns.h"

#include <algorithm>
#include <ranges>
#include <utility>

namespace Libs::Graphics {

namespace {

// So many draws of one list a thread takes at once.
constexpr size_t MaxTaken = 8;
// The game may fill in the values of a draw after its call, but surely before the next one.
constexpr size_t Behind = 1;
// Dwords between two draws. More is a guess gone wrong.
constexpr uint64_t MaxGap = uint64_t {1} << 16u;
// The game makes some of its objects anew for each list.
constexpr size_t MaxLists = 512;

uint64_t Dwords(const uint32_t* from, const uint32_t* to) {
	const auto begin = reinterpret_cast<uint64_t>(from), end = reinterpret_cast<uint64_t>(to);
	return end >= begin ? (end - begin) / sizeof(uint32_t) : UINT64_MAX;
}

} // namespace

EarlyLook::EarlyLook(TableReadAhead& read_ahead, RenderContext* context)
    : m_read_ahead(read_ahead), m_textures(context != nullptr ? std::make_unique<EarlyTextures>(*context) : nullptr) {
	// What was noted before has no lists any more.
	for (auto* ring = EarlyNotes::g_rings.load(std::memory_order_acquire); ring != nullptr; ring = ring->next) {
		ring->tail.store(ring->head.load(std::memory_order_acquire), std::memory_order_release);
	}
	m_seen_done = EarlyNotes::g_all_done.load(std::memory_order_acquire);
	m_read_ahead.SetEarlyLook(this);
}

EarlyLook::~EarlyLook() {
	m_read_ahead.SetEarlyLook(nullptr);
}

void EarlyLook::NextFrame(int64_t seconds) {
	static const bool             allowed = Libs::Graphics::Turns::Allowed("KYTY_EARLY_LOOK");
	static Libs::Graphics::Turns turns;
	if (allowed) EarlyNotes::g_on.store(turns.Next(seconds), std::memory_order_relaxed);
}

bool EarlyLook::HasWork() const noexcept {
	if (m_ready_count.load(std::memory_order_relaxed) != 0 ||
	    EarlyNotes::g_all_done.load(std::memory_order_relaxed) != m_seen_done.load(std::memory_order_relaxed)) {
		return true;
	}
	for (const auto* ring = EarlyNotes::g_rings.load(std::memory_order_acquire); ring != nullptr; ring = ring->next) {
		if (ring->head.load(std::memory_order_relaxed) - ring->tail.load(std::memory_order_relaxed) >=
		    EarlyNotes::Batch / 2u) {
			return true;
		}
	}
	return false;
}

void EarlyLook::Queue(List& list) {
	if (list.busy || list.queued || list.notes.size() <= (list.all ? 0u : Behind)) {
		return;
	}
	list.queued = true;
	m_ready.push_back(&list);
	m_ready_count.store(static_cast<uint32_t>(m_ready.size()), std::memory_order_relaxed);
}

void EarlyLook::Collect() {
	const auto done = EarlyNotes::g_all_done.load(std::memory_order_acquire);
	auto&      all  = m_collected;
	all.clear();
	for (auto* ring = EarlyNotes::g_rings.load(std::memory_order_acquire); ring != nullptr; ring = ring->next) {
		const auto head = ring->head.load(std::memory_order_acquire);
		auto       tail = ring->tail.load(std::memory_order_relaxed);
		for (; tail != head; ++tail) all.push_back(ring->notes[tail % EarlyNotes::Ring::Size]);
		ring->tail.store(tail, std::memory_order_release);
	}
	// A list can go on on another thread.
	std::ranges::sort(all, {}, &EarlyNotes::Note::ticks);
	for (const auto& note: all) {
		if (note.kind == EarlyNotes::Kind::AllDone) {
			for (auto& list: m_lists | std::views::values) {
				list->all = true;
				Queue(*list);
			}
			continue;
		}
		auto& list = m_lists[note.list];
		if (list == nullptr) {
			list        = std::make_unique<List>();
			list->early = TableReadAhead::NewEarlyList();
		}
		list->all  = false;
		list->last = note.ticks;
		list->notes.push_back(note);
		Queue(*list);
	}
	m_seen_done.store(done, std::memory_order_relaxed);
	if (m_lists.size() > MaxLists) [[unlikely]] {
		std::erase_if(m_lists, [](const auto& entry) {
			const auto& list = *entry.second;
			if (list.busy || list.queued || !list.notes.empty()) return false;
			TableReadAhead::RestartEarly(*list.early); // Nobody takes its results from a list that is gone.
			return true;
		});
	}
}

EarlyLook::List* EarlyLook::Begin(Worker& worker) {
	const std::unique_lock lock {m_mutex, std::try_to_lock};
	if (!lock) {
		return nullptr;
	}
	Collect();
	if (m_ready.empty()) {
		return nullptr;
	}
	auto& list = *m_ready.front();
	m_ready.pop_front();
	m_ready_count.store(static_cast<uint32_t>(m_ready.size()), std::memory_order_relaxed);
	list.queued      = false;
	const auto ready = list.notes.size() - std::min(list.notes.size(), list.all ? 0u : Behind);
	const auto taken = list.notes.begin() + static_cast<std::ptrdiff_t>(std::min(ready, MaxTaken));
	worker.notes.assign(list.notes.begin(), taken);
	list.notes.erase(list.notes.begin(), taken);
	list.busy = true;
	return &list;
}

void EarlyLook::End(List& list, Worker& worker, size_t done) {
	const std::lock_guard lock {m_mutex};
	list.busy = false;
	list.notes.insert(list.notes.begin(), worker.notes.begin() + static_cast<std::ptrdiff_t>(done), worker.notes.end());
	Queue(list);
}

void EarlyLook::Look(List& list, const EarlyNotes::Note& note, Worker& worker) {
	const auto* begin = list.end;
	// Else the game has begun anew, or goes on in other memory. What the list had set by then is not followed there.
	if (note.bottom != list.bottom || Dwords(list.end, note.packet) > MaxGap) {
		TableReadAhead::RestartEarly(*list.early);
		m_begun.fetch_add(1, std::memory_order_relaxed);
		begin = Dwords(note.bottom, note.packet) <= MaxGap ? note.bottom : note.packet;
	}
	list.bottom = note.bottom;
	list.end    = note.packet + note.size_dw;
	m_looked[note.kind == EarlyNotes::Kind::Draw ? 0u : 1u].fetch_add(1, std::memory_order_relaxed);
	worker.words.resize(Dwords(begin, list.end));
	if (!m_read_ahead.ReadPackets(reinterpret_cast<uint64_t>(begin), worker.words.data(),
	                              worker.words.size() * sizeof(uint32_t))) [[unlikely]] {
		TableReadAhead::RestartEarly(*list.early);
		m_not_read.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	m_read_ahead.ReadEarly(*list.early, *worker.scratch, begin, worker.words, worker.item);
	if (!worker.item.followed) [[unlikely]] {
		m_not_followed.fetch_add(1, std::memory_order_relaxed);
	}
	for (const auto stage: worker.item.stages) {
		m_read[static_cast<size_t>(stage)].fetch_add(1, std::memory_order_relaxed);
	}
	if (worker.item.stages[1] == StageRead::NoProgram) {
		m_no_pixel_program.fetch_add(1, std::memory_order_relaxed);
	}
	if (g_early_look == 2) [[unlikely]] {
		AddRecord(note, begin, worker);
	}
}

void EarlyLook::AddRecord(const EarlyNotes::Note& note, const uint32_t* begin, const Worker& worker) {
	Record record {.begin      = begin,
	               .size_dw    = static_cast<uint32_t>(worker.words.size()),
	               .draw       = note.kind == EarlyNotes::Kind::Draw,
	               .hash       = HashWords(worker.words, 0),
	               .lists_hash = worker.item.lists_hash,
	               .ticks      = Common::LongFrames::Detail::Ticks(),
	               .lists      = worker.item.lists};
	const std::lock_guard lock {m_records_mutex};
	auto&                 known = m_records[note.packet];
	if (known.missed && known.ticks > note.ticks) {
		m_late++; // It had its turn between the note and the look.
		m_records.erase(note.packet);
		return;
	}
	if (known.missed) {
		m_not_noted++;
	} else if (known.begin != nullptr && known.turns == 0) {
		m_never++;
	}
	known = std::move(record);
}

void EarlyLook::OnTurn(const uint32_t* packet, bool draw, uint32_t number, uint64_t serial, uint64_t submitted) {
	const auto            now = Common::LongFrames::Detail::Ticks();
	const std::lock_guard lock {m_records_mutex};
	auto&                 record = m_records[packet];
	auto&                 turns  = m_turns[Group(draw, number)];
	if (record.begin == nullptr) {
		if (record.missed && record.serial == serial) {
			return; // A run that goes back reads its packets again.
		}
		if (record.missed) m_not_noted++;
		record.missed = true;
		record.ticks  = now;
		record.serial = serial;
		turns.all++;
		return;
	}
	if (record.turns != 0 && record.serial == serial) {
		return;
	}
	m_twice += record.turns == 1u ? 1u : 0u;
	record.turns++;
	record.serial = serial;
	turns.all++;
	turns.looked++;
	const auto read = [&](uint64_t address, uint32_t count) {
		m_turn_words.resize(count);
		return m_read_ahead.ReadPackets(address, m_turn_words.data(), uint64_t {count} * sizeof(uint32_t));
	};
	const bool packets = read(reinterpret_cast<uint64_t>(record.begin), record.size_dw) &&
	                     HashWords(m_turn_words, 0) == record.hash;
	uint64_t   hash    = 0;
	bool       lists   = true;
	for (const auto& list: record.lists) {
		lists = lists && read(list.address, list.count);
		hash  = HashWords(m_turn_words, hash);
	}
	lists = lists && hash == record.lists_hash;
	turns.packets += packets ? 1u : 0u;
	turns.lists += lists ? 1u : 0u;
	turns.both += packets && lists ? 1u : 0u;
	const auto lead = static_cast<int64_t>(submitted - record.ticks);
	turns.before_submission += lead;
	turns.before_turn += static_cast<int64_t>(now - record.ticks);
	turns.ahead += static_cast<double>(lead) >= TicksPerMs() ? 1u : 0u;
}

double EarlyLook::TicksPerMs() const {
	const auto time = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - m_first_time);
	return static_cast<double>(Common::LongFrames::Detail::Ticks() - m_first_ticks) / std::max(time.count(), 0.001);
}

void EarlyLook::Print(std::FILE* out, double frames) {
	const auto take = [&](std::atomic<uint64_t>& sum) {
		return static_cast<double>(sum.exchange(0, std::memory_order_relaxed)) / frames;
	};
	double lost = 0;
	for (auto* ring = EarlyNotes::g_rings.load(std::memory_order_acquire); ring != nullptr; ring = ring->next) {
		lost += take(ring->dropped);
	}
	const auto read = [&](StageRead what) { return take(m_read[static_cast<size_t>(what)]); };
	std::fprintf(out,
	             "  EARLY_LOOK %d per frame: looked at %.1f draws, %.1f dispatches of lists not submitted yet, notes lost "
	             "%.1f | lists begun %.1f, packets not followed %.1f, not readable %.1f | stages: read %.1f, a register not "
	             "set by the list %.1f, no program %.1f (pixel %.1f), given up %.1f, no room %.1f\n",
	             g_early_look, take(m_looked[0]), take(m_looked[1]), lost, take(m_begun), take(m_not_followed),
	             take(m_not_read), read(StageRead::Made), read(StageRead::NoRegisters), read(StageRead::NoProgram),
	             take(m_no_pixel_program), read(StageRead::GaveUp), read(StageRead::NoRoom));
	m_read[static_cast<size_t>(StageRead::None)] = 0;
	if (m_textures != nullptr) {
		m_textures->Print(out, frames);
	}
	for (const bool draw: {true, false}) {
		std::array<double, static_cast<size_t>(Seen::Kinds)> seen {};
		for (size_t i = 0; i < seen.size(); ++i) seen[i] = take(m_read_ahead.EarlyCount(draw, static_cast<Seen>(i)));
		const auto of = [&](Seen what) { return seen[static_cast<size_t>(what)]; };
		const auto came = of(Seen::Same) + of(Seen::CardPage) + of(Seen::Changed) + of(Seen::OtherInputs) + of(Seen::Nothing) +
		                  of(Seen::Wrong);
		const auto share = [&](double part) { return 100.0 * part / std::max(came, 1e-9); };
		std::fprintf(out,
		             "    stages of submitted %s that the helper came to: %.1f, early result taken over for %.1f %% (beside the "
		             "card's bytes %.1f %%), changed %.1f %%, other registers %.1f %%, none there %.1f %% | taken by other "
		             "threads where the helper had none: %.1f, did not hold %.1f | wrong %.0f in all%s\n",
		             draw ? "draws" : "dispatches", came, share(of(Seen::Same) + of(Seen::CardPage)), share(of(Seen::CardPage)),
		             share(of(Seen::Changed)), share(of(Seen::OtherInputs)), share(of(Seen::Nothing)), of(Seen::Instead),
		             of(Seen::InsteadChanged), of(Seen::Wrong) * frames, g_early_look == 2 ? "" : " (not checked)");
	}
	if (g_early_look != 2) {
		return;
	}
	constexpr std::array names {"draws, first 200 of a list", "draws behind them", "dispatches, first 200 of a list",
	                            "dispatches behind them"};
	static_assert(names.size() == Groups && FirstOfList == 200);
	const auto per_ms = TicksPerMs();
	const auto now    = Common::LongFrames::Detail::Ticks();
	const std::lock_guard lock {m_records_mutex};
	// What is older than a second will not come any more.
	std::erase_if(m_records, [&](const auto& entry) {
		const auto& record = entry.second;
		if (static_cast<double>(now - record.ticks) < 1000.0 * per_ms) return false;
		m_not_noted += record.missed ? 1u : 0u;
		m_never += !record.missed && record.turns == 0 ? 1u : 0u;
		return true;
	});
	for (size_t i = 0; i < Groups; ++i) {
		const auto turns  = std::exchange(m_turns[i], {});
		const auto looked = static_cast<double>(std::max<uint64_t>(turns.looked, 1));
		const auto share  = [&](uint64_t part) { return 100.0 * static_cast<double>(part) / looked; };
		std::fprintf(out,
		             "    %s: %.1f, looked at before %.1f | of these, as they were then: packets %.1f %%, register lists "
		             "%.1f %%, both %.1f %% | the look was %.2f ms before the submission (1 ms or more for %.0f %%), %.2f "
		             "before the turn\n",
		             names[i], static_cast<double>(turns.all) / frames, static_cast<double>(turns.looked) / frames,
		             share(turns.packets), share(turns.lists), share(turns.both),
		             static_cast<double>(turns.before_submission) / looked / per_ms, share(turns.ahead),
		             static_cast<double>(turns.before_turn) / looked / per_ms);
	}
	const auto per_frame = [&](uint64_t& sum) { return static_cast<double>(std::exchange(sum, 0)) / frames; };
	std::fprintf(out,
	             "    looked at, but never came to a turn %.1f, came in a second list %.1f | had their turn before the look "
	             "%.1f, were never noted %.1f\n",
	             per_frame(m_never), per_frame(m_twice), per_frame(m_late), per_frame(m_not_noted));
}

} // namespace Libs::Graphics
