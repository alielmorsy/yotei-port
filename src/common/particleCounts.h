// KYTY_LAST_PARTICLE_COUNT, for Ghost of Yotei 1.512. Before each step of a particle emitter the
// game reads how many particles the GPU left alive in the last one, and so waits for the GPU once a
// frame. Here it gets an upper bound instead: the newest count that is finished, and all that was
// spawned since. The game only sizes memory and dispatches with it. The shaders stop at the exact
// count, which the GPU copies for them (CopyParticleCount), so they read no slot that is not filled.
// Emitters for which a bound will not do still wait, see Reason.
#ifndef KYTY_COMMON_PARTICLE_COUNTS_H_
#define KYTY_COMMON_PARTICLE_COUNTS_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>

namespace ParticleCounts {

// Check waits as without this and compares, both the bound with the count and the GPU's copy with it.
enum class Mode : uint8_t { Off, On, Check };

[[nodiscard]] inline Mode ParseMode(const char* text) noexcept {
	switch (text != nullptr ? text[0] : '0') {
		case '1': return Mode::On;
		case '2': return Mode::Check;
		default: return Mode::Off;
	}
}

// Of an emitter's record, of 64 bytes. The step before it was made anew.
constexpr uint64_t AliveOffset = 0x04;
// Of an emitter's constants, which its shaders read through their first user data.
constexpr uint64_t CapacityOffset = 0x2c, CountOffset = 0x30;

// Why an emitter waits for its exact count.
enum Reason : uint32_t {
	Maximum,   // The game cut its capacity to the maximum, so what was spawned is not known.
	KeepAlive, // It spawns one particle less the count, so a bound delays or removes that one.
	BoxCentre, // The game reads the box of this step too.
	List1c,    // The game copies GPU-written lists, whose lengths lie at +0x1c and +0x20.
	List20,
	Children,  // Another emitter spawns from its old particles, up to the count the game has.
	Overdue,   // No count came back for the last steps.
	NoRoom,    // More emitters than Table holds.
	ReasonCount
};
constexpr std::array<const char*, ReasonCount> ReasonNames {
    "maximum", "keep_alive", "box_centre", "list_1c", "list_20", "children", "overdue", "no_room"};

template <typename T>
[[nodiscard]] T At(uint64_t address) noexcept {
	T value;
	std::memcpy(&value, reinterpret_cast<const void*>(address), sizeof(value));
	return value;
}

// What one emitter can have at most. Only the game's thread uses it.
struct Ledger {
	static constexpr uint32_t MaxAge  = 8;         // Steps without a finished count.
	static constexpr uint32_t Unknown = 1u << 20u; // More than all emitters together can have.

	uint32_t total      = 0; // Spawned so far. Wraps; only differences over a few steps count.
	uint32_t base_count = Unknown; // A finished count, and the total when it was the emitter's.
	uint32_t base_total = 0;
	uint32_t age        = 0;

	// Before a count is taken: accounts for the step since the last one, for which the game added what
	// it spawned to the count it had been given.
	void Step(uint32_t capacity, uint32_t given, bool cut) noexcept {
		if (given == 0) { // Reset by the game, or a bound of 0: then there was none.
			Exact(0);
		}
		total += cut ? Unknown : capacity > given ? capacity - given : 0;
	}
	// The count now.
	void Exact(uint32_t count) noexcept {
		base_count = count;
		base_total = total;
		age        = 0;
	}
	// A count of an earlier step, with the total then. One from before the known one tells nothing.
	void Learn(uint32_t count, uint32_t at) noexcept {
		if (static_cast<int32_t>(at - base_total) >= 0) {
			base_count = count;
			base_total = at;
			age        = 0;
		}
	}
	// No step leaves more alive than the game made room for.
	[[nodiscard]] uint32_t Bound(uint32_t capacity) const noexcept {
		return std::min(capacity, base_count + (total - base_total));
	}
};

// A count as the game has it, for the GPU thread.
struct Handover {
	uint64_t record  = 0;
	uint32_t count   = 0;
	uint32_t total   = 0; // Of the ledger.
	uint32_t version = 0;
};

// An emitter, by the address of its constants, which it keeps while it exists.
class Slot {
public:
	std::atomic<uint64_t> constants {0};

	// The game's thread.
	Ledger   ledger;
	uint64_t last_record = 0;

	void Hand(uint64_t record, uint32_t count) noexcept {
		const auto version = m_version.load(std::memory_order_relaxed);
		m_version.store(version + 1u, std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_release);
		m_record.store(record, std::memory_order_relaxed);
		m_count.store(count, std::memory_order_relaxed);
		m_total.store(ledger.total, std::memory_order_relaxed);
		m_version.store(version + 2u, std::memory_order_release);
	}
	void Clear() noexcept {
		if (m_record.load(std::memory_order_relaxed) != 0) {
			Hand(0, 0);
		}
	}
	void Learn() noexcept {
		if (const auto delivered = m_delivered.load(std::memory_order_acquire); delivered != m_seen) {
			m_seen           = delivered;
			const auto known = m_known.load(std::memory_order_relaxed);
			ledger.Learn(static_cast<uint32_t>(known), static_cast<uint32_t>(known >> 32u));
		}
	}

	// The GPU thread. False without a count that was handed over.
	[[nodiscard]] bool Read(Handover& handed) const noexcept {
		handed.version = m_version.load(std::memory_order_acquire);
		handed.record  = m_record.load(std::memory_order_relaxed);
		handed.count   = m_count.load(std::memory_order_relaxed);
		handed.total   = m_total.load(std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_acquire);
		return handed.record != 0 && (handed.version & 1u) == 0 &&
		       m_version.load(std::memory_order_relaxed) == handed.version;
	}
	uint32_t copied = 0; // The version whose count was last copied for the ledger.

	// One thread at a time, in the order of the steps: the count the GPU had for a hand-over.
	void Deliver(uint32_t count, uint32_t total) noexcept {
		m_known.store(uint64_t {total} << 32u | count, std::memory_order_relaxed);
		m_delivered.fetch_add(1, std::memory_order_release);
	}

private:
	std::atomic<uint32_t> m_version {0}; // Odd while Hand writes.
	std::atomic<uint32_t> m_count {0}, m_total {0};
	std::atomic<uint64_t> m_record {0};
	std::atomic<uint64_t> m_known {0};
	std::atomic<uint32_t> m_delivered {0};
	uint32_t              m_seen = 0;
};

// shortcut: slots are never given back, emitters beyond them wait (no_room); free them if that shows.
class Table {
public:
	static constexpr uint32_t Bits = 14, Probes = 16;

	// Only the game's thread adds.
	[[nodiscard]] Slot* Insert(uint64_t constants) noexcept {
		return Search(constants, [constants](Slot& slot) {
			slot.constants.store(constants, std::memory_order_release);
			return &slot;
		});
	}
	[[nodiscard]] Slot* Find(uint64_t constants) noexcept {
		return Search(constants, [](Slot&) -> Slot* { return nullptr; });
	}

private:
	template <typename Free>
	Slot* Search(uint64_t constants, Free&& free) noexcept {
		auto index = (constants * 0x9e3779b97f4a7c15ull) >> (64u - Bits);
		for (uint32_t probe = 0; probe < Probes; ++probe, ++index) {
			auto&      slot = m_slots[index % (1u << Bits)];
			const auto key  = slot.constants.load(std::memory_order_acquire);
			if (key == constants) return &slot;
			if (key == 0) return free(slot);
		}
		return nullptr;
	}

	std::unique_ptr<Slot[]> m_slots = std::make_unique<Slot[]>(size_t {1} << Bits);
};

struct Stats {
	using Counter = std::atomic<uint64_t>;
	Counter                          handed {0}, open {0}, frames {0}, frames_waited {0};
	std::array<Counter, ReasonCount> waits {}, frames_only {};
	std::atomic<uint32_t>            frame_reasons {0};
	Counter                          copied {0}, no_word {0}, other_value {0}; // Of dispatches.
	// Of counts handed over against the real ones, and of the GPU's copies in check mode.
	Counter compared {0}, higher {0}, excess {0}, most_excess {0}, too_low {0}, most_missing {0};
	Counter card_compared {0}, card_wrong {0};
};
inline Stats g_stats;

inline std::atomic<Table*> g_table {nullptr}; // Null while off.
inline Mode                g_mode = Mode::Off;

[[nodiscard]] inline bool Enabled() noexcept {
	return g_table.load(std::memory_order_acquire) != nullptr;
}
// Before the game runs.
inline void Start(Mode mode) {
	g_mode = mode;
	delete g_table.exchange(mode != Mode::Off ? new Table : nullptr, std::memory_order_acq_rel);
}

inline void Add(Stats::Counter& counter, uint64_t amount = 1) noexcept {
	counter.fetch_add(amount, std::memory_order_relaxed);
}

inline void NoteDifference(uint32_t given, uint32_t real) noexcept {
	const auto raise = [](Stats::Counter& most, uint64_t value) {
		if (value > most.load(std::memory_order_relaxed)) most.store(value, std::memory_order_relaxed);
	};
	Add(g_stats.compared);
	if (given > real) {
		Add(g_stats.higher);
		Add(g_stats.excess, given - real);
		raise(g_stats.most_excess, given - real);
	} else if (given < real) [[unlikely]] {
		Add(g_stats.too_low);
		raise(g_stats.most_missing, real - given);
	}
}

// The GPU's count for a hand-over has landed in host memory.
inline void NoteCopy(Slot& slot, const Handover& handed, uint32_t count) noexcept {
	if (g_mode == Mode::Check) [[unlikely]] {
		Add(g_stats.card_compared);
		if (count != handed.count) Add(g_stats.card_wrong);
	} else {
		NoteDifference(handed.count, count);
	}
	slot.Deliver(count, handed.total);
}

// Whether an emitter of the same effect spawns from the old particles of this one.
[[nodiscard]] inline bool HasChildren(uint64_t emitter, uint64_t definition) noexcept {
	const auto effect = At<uint64_t>(emitter + 0x38);
	if (effect == 0) {
		return false;
	}
	const auto name  = At<uint64_t>(definition + 0x18);
	auto       other = At<uint64_t>(effect + 0x60);
	for (uint32_t i = 0; other != 0 && i < 256; ++i, other = At<uint64_t>(other + 0xf8)) {
		const auto its = At<uint64_t>(other + 0x30);
		if (At<uint32_t>(its + 0x168) == 1 &&
		    (At<uint64_t>(other + 0x40) == emitter || At<uint64_t>(its + 0x170) == name)) {
			return true;
		}
	}
	return other != 0;
}

// ReasonCount if the bound will do.
[[nodiscard]] inline Reason ReasonToWait(uint64_t emitter, uint64_t definition, const Ledger& ledger,
                                         uint32_t capacity, uint32_t given, bool cut) noexcept {
	if (cut) return Maximum;
	// A step that spawned less than nothing was of that kind, whatever the emitter does now.
	if ((At<uint32_t>(definition + 0x168) == 4 && At<uint8_t>(emitter + 0x90) == 0) || capacity < given)
		return KeepAlive;
	if (At<uint32_t>(definition + 0xb8) == 0) return List1c;
	if (At<uint32_t>(definition + 0x220) == 0) return List20;
	// It moves what is attached to the emitter: an effect or a list of them.
	if (At<uint32_t>(definition + 0x80) == 1 &&
	    (At<uint64_t>(emitter + 0xb8) != UINT64_MAX || At<int32_t>(emitter + 0x1a8) > 0))
		return BoxCentre;
	if (ledger.age >= Ledger::MaxAge) return Overdue;
	if (HasChildren(emitter, definition)) return Children;
	return ReasonCount;
}

// The game's thread, in place of its load of the count: what the game gets. closed(address) tells
// whether the load would wait. The emitter has a record.
template <typename Closed>
[[nodiscard]] uint32_t Take(uint64_t emitter, Closed&& closed) noexcept {
	const auto constants = At<uint64_t>(emitter + 0x118);
	const auto record    = At<uint64_t>(emitter + 0x120);
	const auto load      = [record] {
		return *reinterpret_cast<const volatile uint32_t*>(record + AliveOffset);
	};
	const auto wait = [&](Reason reason) {
		Add(g_stats.waits[reason]);
		g_stats.frame_reasons.fetch_or(1u << reason, std::memory_order_relaxed);
		return load();
	};
	auto* slot = g_table.load(std::memory_order_relaxed)->Insert(constants);
	if (slot == nullptr) [[unlikely]] {
		return closed(record + AliveOffset) ? wait(NoRoom) : load();
	}
	const auto definition = At<uint64_t>(emitter + 0x30);
	const auto capacity   = At<uint32_t>(constants + CapacityOffset);
	const auto given      = At<uint32_t>(constants + CountOffset);
	const auto maximum    = At<uint32_t>(definition + 0xbc);
	const bool cut        = maximum != 0 && capacity >= maximum;
	const bool check      = g_mode == Mode::Check;
	auto&      ledger     = slot->ledger;
	ledger.Step(capacity, given, cut);
	slot->Learn();
	// In check mode the first wait of a frame opens the pages of the others, which would be closed
	// without it. There a new record stands for a closed page.
	const bool fresh = std::exchange(slot->last_record, record) != record;
	if (check ? !fresh : !closed(record + AliveOffset)) {
		const auto count = load();
		Add(g_stats.open);
		ledger.Exact(count);
		slot->Clear();
		return count;
	}
	const auto reason = ReasonToWait(emitter, definition, ledger, capacity, given, cut);
	const auto bound  = ledger.Bound(capacity);
	if (reason != ReasonCount) {
		const auto count = wait(reason);
		ledger.Exact(count);
		check && count != 0 ? slot->Hand(record, count) : slot->Clear();
		return count;
	}
	Add(g_stats.handed);
	ledger.age++;
	auto count = bound;
	if (check) [[unlikely]] {
		count = load();
		NoteDifference(bound, count);
	}
	// 0 is always exact.
	count != 0 ? slot->Hand(record, count) : slot->Clear();
	return count;
}

inline void EndFrame() noexcept {
	Add(g_stats.frames);
	if (const auto reasons = g_stats.frame_reasons.exchange(0, std::memory_order_relaxed); reasons != 0) {
		Add(g_stats.frames_waited);
		if (std::has_single_bit(reasons)) Add(g_stats.frames_only[std::countr_zero(reasons)]);
	}
}

// Clears what it prints, but for the errors.
inline void Print(FILE* out) {
	auto&        s      = g_stats;
	const auto   take   = [](Stats::Counter& counter) { return counter.exchange(0, std::memory_order_relaxed); };
	const auto   frames = static_cast<double>(std::max<uint64_t>(take(s.frames), 1));
	const auto   each   = [&](Stats::Counter& counter) { return static_cast<double>(take(counter)) / frames; };
	const auto   number = [](uint64_t value) { return static_cast<unsigned long long>(value); };
	const double handed = each(s.handed), open = each(s.open), waited = each(s.frames_waited);
	std::fprintf(out,
	             "  PARTICLE_COUNTS%s per frame: %s %.2f, on open pages %.2f | in %.1f%% of the frames one "
	             "waited; each reason, and share of the frames with only that one:",
	             g_mode == Mode::Check ? " (check)" : "",
	             g_mode == Mode::Check ? "could be handed over" : "handed over", handed, open, 100 * waited);
	for (uint32_t i = 0; i < ReasonCount; ++i) {
		const double waits = each(s.waits[i]), only = each(s.frames_only[i]);
		std::fprintf(out, " %s %.2f (%.1f%%)", ReasonNames[i], waits, 100 * only);
	}
	const auto compared = take(s.compared), higher = take(s.higher), excess = take(s.excess);
	const double copied = each(s.copied), no_word = each(s.no_word), other = each(s.other_value);
	std::fprintf(out,
	             "\n    counts against the real ones: %llu compared, %llu higher, by %.1f on average and %llu "
	             "at most | too low in all %llu, by %llu at most | dispatches with the GPU's count %.2f, "
	             "without a place for it %.2f, with another value %.2f",
	             number(compared), number(higher),
	             static_cast<double>(excess) / static_cast<double>(std::max<uint64_t>(higher, 1)),
	             number(take(s.most_excess)), number(s.too_low.load(std::memory_order_relaxed)),
	             number(s.most_missing.load(std::memory_order_relaxed)), copied, no_word, other);
	if (g_mode == Mode::Check) {
		std::fprintf(out, " | GPU copies compared %llu, wrong in all %llu", number(take(s.card_compared)),
		             number(s.card_wrong.load(std::memory_order_relaxed)));
	}
	std::fprintf(out, "\n");
}

} // namespace ParticleCounts

#endif // KYTY_COMMON_PARTICLE_COUNTS_H_
