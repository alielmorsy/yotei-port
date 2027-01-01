// Draws and dispatches that are looked at before their list is submitted (KYTY_EARLY_LOOK). Included by
// TableReadAheadTests.cpp behind its helpers. No draw threads run: the test notes and looks itself.

#include "graphics/host_gpu/renderer/earlyLook.h"

#include <latch>

namespace Libs::Graphics {

struct EarlyLookTestAccess {
	// The private sums, those of all groups together.
	struct Sums {
		uint64_t looked = 0;
		uint64_t made = 0, no_registers = 0, no_program = 0, gave_up = 0, no_room = 0;
		uint64_t begun = 0, not_followed = 0, not_read = 0;
		uint64_t turns = 0, found = 0, packets = 0, lists = 0, both = 0;
		uint64_t same = 0, card_page = 0, changed = 0, other_inputs = 0, nothing = 0;
		uint64_t instead = 0, instead_changed = 0, wrong = 0;
		uint64_t never = 0, twice = 0, late = 0, not_noted = 0;

		bool operator==(const Sums&) const = default;
	};

	static Sums Of(const EarlyLook& look) {
		using Read = TableReadAhead::StageRead;
		using Seen = EarlyLook::Seen;
		const auto read = [&](Read what) { return look.m_read[static_cast<size_t>(what)].load(); };
		Sums       sums {.looked       = look.m_looked[0].load() + look.m_looked[1].load(),
		                 .made         = read(Read::Made),
		                 .no_registers = read(Read::NoRegisters),
		                 .no_program   = read(Read::NoProgram),
		                 .gave_up      = read(Read::GaveUp),
		                 .no_room      = read(Read::NoRoom),
		                 .begun        = look.m_begun.load(),
		                 .not_followed = look.m_not_followed.load(),
		                 .not_read     = look.m_not_read.load(),
		                 .never        = look.m_never,
		                 .twice        = look.m_twice,
		                 .late         = look.m_late,
		                 .not_noted    = look.m_not_noted};
		for (size_t group = 0; group < EarlyLook::Groups; ++group) {
			const auto& turns = look.m_turns[group];
			sums.turns += turns.all;
			sums.found += turns.looked;
			sums.packets += turns.packets;
			sums.lists += turns.lists;
			sums.both += turns.both;
		}
		for (const bool draw: {false, true}) {
			const auto seen = [&](Seen what) { return look.m_read_ahead.EarlyCount(draw, what).load(); };
			sums.same += seen(Seen::Same);
			sums.card_page += seen(Seen::CardPage);
			sums.changed += seen(Seen::Changed);
			sums.other_inputs += seen(Seen::OtherInputs);
			sums.nothing += seen(Seen::Nothing);
			sums.instead += seen(Seen::Instead);
			sums.instead_changed += seen(Seen::InsteadChanged);
			sums.wrong += seen(Seen::Wrong);
		}
		return sums;
	}
};

} // namespace Libs::Graphics

namespace {

using EarlySums = Libs::Graphics::EarlyLookTestAccess::Sums;

constexpr uint64_t PairsAt    = GuestBase + 0x20000; // The register list of these cases.
constexpr uint64_t UserDataAt = ListAt + 9u * 4u;    // The low user data word of a list's first dispatch.

void StorePairs(uint64_t table) {
	Guest::Write(PairsAt, std::array {Pm4::COMPUTE_USER_DATA_0, static_cast<uint32_t>(table),
	                                  Pm4::COMPUTE_USER_DATA_0 + 1u, static_cast<uint32_t>(table >> 32u)});
}

void UserList(Commands& list, uint32_t count) {
	list.Packet(Pm4::IT_SET_SH_REG_INDIRECT,
	            {static_cast<uint32_t>(PairsAt), static_cast<uint32_t>(PairsAt >> 32u), 0u, count});
}

// A read-ahead that knows the shader, and a look at lists of dispatches.
struct EarlyCase {
	const IR::ResourcePlan                plan = TablePlan(ShaderType::Compute);
	TableReadAhead                        ahead {TestMemory, false};
	EarlyLook                             look {ahead};
	EarlyLook::Worker                     worker = look.NewWorker();
	TableReadAhead::Taker                 taker;
	std::shared_ptr<TableReadAhead::List> submitted;

	EarlyCase() {
		Guest::Reset();
		StoreTables();
		Learn(ahead, plan, ShaderA);
	}

	// The list object stands for the game's.
	void Note(const Commands& list, size_t index) {
		EarlyNotes::Add(EarlyNotes::Kind::Dispatch, &list, reinterpret_cast<const uint32_t*>(list.base),
		                list.work[index], 5u);
	}
	void Look() {
		while (look.DoSome(worker, [] { return false; })) {
		}
	}
	// Nothing more comes before the submission, so the last dispatch is looked at too.
	void AllDone() {
		EarlyNotes::Add(EarlyNotes::Kind::AllDone, nullptr, nullptr, nullptr, 0);
		Look();
	}
	void NoteAll(const Commands& list) {
		for (size_t i = 0; i < list.work.size(); ++i) Note(list, i);
		AllDone();
	}
	// Submits what lies in memory now and begins it on the GPU thread.
	void Submit(const Commands& list) {
		submitted = ahead.Submit(0, {reinterpret_cast<const uint32_t*>(list.base), list.words.size()});
		Await(ahead);
		ahead.Begin(submitted.get());
	}
	void Turn(const Commands& list, size_t index) { ahead.NextPacket(list.work[index], Pm4::IT_DISPATCH_DIRECT); }
	// A draw thread asks for the stage of the last turn, with the table that is current then.
	void Ask(uint64_t table) {
		const std::array user_data {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u)};
		constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
		auto runtime             = DirectRuntime(user_data, ShaderA);
		runtime.workgroup_counts = groups;
		Taken                  taken;
		TableReadAhead::Origin read;
		(void)ahead.TakeAhead(ahead.Here(), taker, plan, runtime, taken.resources, taken.specialization, read);
	}
	[[nodiscard]] EarlySums Sums() const { return EarlyLookTestAccess::Of(look); }
};

// Each thread has a ring of its own. Notes are told apart by their size.
void TestEarlyRings() {
	constexpr uint32_t Size = EarlyNotes::Ring::Size, More = 10;

	const auto add = [](uint32_t count, EarlyNotes::Ring*& ring) {
		for (uint32_t i = 0; i < count; ++i) {
			EarlyNotes::Add(EarlyNotes::Kind::Draw, nullptr, nullptr, nullptr, i);
		}
		ring = EarlyNotes::t_ring;
	};
	const auto in_order = [](const EarlyNotes::Ring& ring) {
		const auto tail = ring.tail.load();
		if (ring.head.load() - tail != Size) return false;
		for (uint32_t i = 0; i < Size; ++i) {
			if (ring.notes[(tail + i) % Size].size_dw != i) return false;
		}
		return true;
	};
	EarlyNotes::Ring* full = nullptr;
	std::jthread([&] { add(Size + More, full); }).join();
	Check(in_order(*full), "a full ring lost notes, overwrote them or changed their order");
	Check(full->dropped.load() == More, "a full ring did not count what it dropped");

	EarlyNotes::Ring* rings[2] {};
	{
		std::latch start {2};
		const auto run = [&](uint32_t index) {
			start.arrive_and_wait();
			add(Size, rings[index]);
		};
		std::jthread first(run, 0u), second(run, 1u);
	}
	Check(rings[0] != rings[1], "two threads share a ring");
	for (const auto* ring: rings) {
		Check(in_order(*ring) && ring->dropped.load() == 0u, "two threads adding at once lost notes");
	}
}

// Three dispatches, the second with its user data from a register list. The word at address, if not 0, changes
// between the look and the turns. tables: what the GPU thread uses at each turn.
EarlySums TurnAfterChange(uint64_t address, uint32_t value, const std::array<uint32_t, 3>& tables) {
	EarlyCase early;
	Commands  list {ListAt};
	list.Compute(ShaderA, Table(0));
	list.Dispatch();
	list.Compute(ShaderA, Table(1));
	UserList(list, 2u);
	list.Dispatch();
	list.Compute(ShaderA, Table(3));
	list.Dispatch();
	list.Store();
	StorePairs(Table(2));
	early.NoteAll(list);
	if (address != 0) Guest::Write(address, std::array {value});
	early.Submit(list);
	for (size_t i = 0; i < tables.size(); ++i) {
		early.Turn(list, i);
		early.Ask(Table(tables[i]));
	}
	early.ahead.End(true);
	return early.Sums();
}

// What was read ahead is found at the turn, and each kind of change shows in its own sums only.
void TestEarlyChanges() {
	const EarlySums same {.looked = 3, .made = 3, .begun = 1, .turns = 3, .found = 3, .packets = 3, .lists = 3,
	                      .both = 3, .same = 3};
	Check(TurnAfterChange(0, 0, {0, 2, 3}) == same, "unchanged dispatches were not read, found or the same");

	auto other         = same;
	other.same         = 2;
	other.other_inputs = 1;
	other.both         = 2;
	auto expected      = other;
	expected.packets   = 2;
	Check(TurnAfterChange(UserDataAt, static_cast<uint32_t>(Table(4)), {4, 2, 3}) == expected,
	      "a user data word changed in the packets was not counted as such");
	expected       = other;
	expected.lists = 2;
	Check(TurnAfterChange(PairsAt + 4u, static_cast<uint32_t>(Table(5)), {0, 5, 3}) == expected,
	      "a word changed in a register list was not counted as such");
	expected         = same;
	expected.same    = 2;
	expected.changed = 1;
	Check(TurnAfterChange(Table(3) + 8u, 0x99u, {0, 2, 3}) == expected, "a changed table word was not counted as such");
}

// The newest dispatch waits: the game may still fill it in until the next note.
void TestEarlyBehind() {
	// So many notes in a ring are worth a look without AllDone.
	constexpr uint32_t Step = EarlyNotes::Batch / 2u, Patched = Step - 1u;

	EarlyCase early;
	Commands  list {ListAt};
	size_t    count_at = 0;
	for (uint32_t i = 0; i < 2u * Step; ++i) {
		list.Compute(ShaderA, Table(i));
		if (i == Patched) {
			UserList(list, 0u);
			count_at = list.words.size() - 1u;
		}
		list.Dispatch();
	}
	list.Store();
	StorePairs(Table(40));
	for (uint32_t i = 0; i < Step; ++i) early.Note(list, i);
	early.Look();
	Check(early.Sums().looked == Step - 1u, "the newest dispatch did not wait for the next note");
	list.words[count_at] = 2u; // As the game fills a packet in after its call.
	list.Store();
	for (uint32_t i = Step; i < 2u * Step; ++i) early.Note(list, i);
	early.Look();
	Check(early.Sums().looked == 2u * Step - 1u, "the next note did not release the dispatch before it");
	early.AllDone();
	Check(early.Sums().looked == 2u * Step, "AllDone did not release the last dispatch");
	early.Submit(list);
	early.Turn(list, Patched);
	early.Ask(Table(40));
	early.ahead.End(true);
	Check(early.Sums() == EarlySums {.looked = 2u * Step, .made = 2u * Step, .begun = 1, .turns = 1, .found = 1,
	                                 .packets = 1, .lists = 1, .both = 1, .same = 2u * Step},
	      "a number of registers patched before the next note was not seen");
}

void TestEarlyUnsetRegister() {
	EarlyCase early;
	Commands  list {ListAt};
	list.Packet(Pm4::IT_SET_SH_REG, {Pm4::COMPUTE_PGM_LO, static_cast<uint32_t>(ShaderA >> 8u),
	                                 static_cast<uint32_t>(ShaderA >> 40u)});
	list.Packet(Pm4::IT_SET_SH_REG, {Pm4::COMPUTE_PGM_RSRC2, 2u << 1u});
	list.Dispatch(); // No packet has set the user data.
	list.Store();
	early.NoteAll(list);
	early.Submit(list);
	early.Turn(list, 0);
	early.Ask(Table(0));
	early.ahead.End(true);
	Check(early.Sums() == EarlySums {.looked = 1, .no_registers = 1, .begun = 1, .turns = 1, .found = 1, .packets = 1,
	                                 .lists = 1, .both = 1},
	      "a stage with a register the list never set was read or found");
}

// The same list object records again into the same memory before its first recording had a turn.
void TestEarlyRecordedAgain() {
	EarlyCase early;
	Commands  list {ListAt};
	const auto record = [&](uint32_t table) {
		list = Commands {ListAt};
		list.Compute(ShaderA, Table(table));
		list.Dispatch();
		list.Dispatch();
		list.Store();
		early.NoteAll(list);
	};
	record(0);
	record(7);
	early.Submit(list);
	early.Turn(list, 0);
	early.Ask(Table(7));
	early.Ask(Table(7)); // A result is there once, and the old one is not behind it.
	early.ahead.End(true);
	Check(early.Sums() == EarlySums {.looked = 4, .made = 4, .begun = 2, .turns = 1, .found = 1, .packets = 1,
	                                 .lists = 1, .both = 1, .same = 2, .never = 2},
	      "a list recorded again kept its registers or old results, or its unused records were not counted");
}

void TestEarlySubmittedTwice() {
	EarlyCase early;
	Commands  list {ListAt};
	list.Compute(ShaderA, Table(0));
	list.Dispatch();
	list.Dispatch();
	list.Store();
	early.NoteAll(list);

	early.Submit(list);
	early.Turn(list, 0);
	const auto first = early.ahead.Here();
	early.Turn(list, 1);
	early.ahead.Rewind(first);
	early.Turn(list, 1);
	early.ahead.End(true);
	Check(early.Sums().turns == 2u && early.Sums().twice == 0u, "a list that went back counted a turn twice");

	// A third submission is not another second one.
	for (uint32_t i = 0; i < 2u; ++i) {
		early.Submit(list);
		early.Turn(list, 0);
		early.ahead.End(true);
	}
	Check(early.Sums() == EarlySums {.looked = 2, .made = 2, .begun = 1, .turns = 4, .found = 4, .packets = 4,
	                                 .lists = 4, .both = 4, .same = 2, .nothing = 4, .twice = 1},
	      "a list submitted again was not counted once");
}

void TestEarlyLateAndNotNoted() {
	EarlyCase early;
	Commands  list {ListAt};
	list.Compute(ShaderA, Table(0));
	list.Dispatch();
	list.Dispatch();
	list.Store();
	const auto turn = [&](size_t index) {
		early.Submit(list);
		early.Turn(list, index);
		early.ahead.End(true);
	};
	early.Note(list, 0);
	turn(0); // Before the look.
	early.AllDone();
	Check(early.Sums().late == 1u && early.Sums().not_noted == 0u, "a turn before the look was not counted as late");

	turn(1); // Never noted so far.
	turn(1);
	Check(early.Sums().not_noted == 1u, "a second turn did not count a dispatch that was never noted");
	early.Note(list, 1);
	early.AllDone();
	Check(early.Sums() == EarlySums {.looked = 2, .made = 2, .begun = 1, .turns = 3, .same = 1, .nothing = 5, .late = 1,
	                                 .not_noted = 2},
	      "a later note did not count a turn without one");
}

void TestEarlyBadPackets() {
	EarlyCase early;
	Commands  list {ListAt};
	list.Compute(ShaderA, Table(0));
	list.Dispatch();
	list.words.insert(list.words.end(), {0u, 0u}); // A type 0 header.
	list.Dispatch();
	list.Dispatch(); // The registers of before are forgotten.
	list.Compute(ShaderA, Table(3));
	list.Dispatch();
	list.Store();
	early.NoteAll(list);
	Check(early.Sums() == EarlySums {.looked = 4, .made = 2, .no_registers = 1, .begun = 1, .not_followed = 1},
	      "packets that make no sense did not forget the registers, or ended the look for good");
}

// The helper takes over what was read early, and the GPU thread gets what it would have read itself.
void TestEarlyTakenOver(int mode) {
	g_early_look = mode;
	EarlyCase early;
	Commands  list = Dispatches(3);
	list.Store();
	early.NoteAll(list);
	Guest::Write(Table(1) + 8u, std::array {0x99u});
	early.Submit(list);
	for (uint32_t i = 0; i < 3u; ++i) {
		early.Turn(list, i);
		Taken taken;
		Check(Take(early.ahead, early.plan, ShaderA, Table(i), taken) &&
		          SameAsDirect(early.plan, ShaderA, Table(i), taken),
		      "an early result was not handed over, or is not what the GPU thread would have read");
	}
	early.ahead.End(true);
	const auto sums = early.Sums();
	Check(sums.same == 2u && sums.changed == 1u && sums.nothing == 0u && sums.wrong == 0u,
	      "what was handed over was not counted");
}

// Where the helper has nothing a draw thread takes the early result, if it still holds.
void TestEarlyInstead(int mode) {
	g_early_look = mode;
	EarlyCase early;
	Commands  list = Dispatches(2);
	list.Store();
	early.NoteAll(list);
	// A list that ends before the first dispatch: the helper does not come to it.
	const auto* begin = reinterpret_cast<const uint32_t*>(list.base);
	early.submitted   = early.ahead.Submit(0, {begin, static_cast<size_t>(list.work[0] - begin)});
	Await(early.ahead);
	Guest::Write(Table(1) + 8u, std::array {0x99u});
	for (uint32_t i = 0; i < 2u; ++i) {
		const std::array user_data {static_cast<uint32_t>(Table(i)), static_cast<uint32_t>(Table(i) >> 32u)};
		constexpr std::array<uint32_t, 3> groups {1u, 1u, 1u};
		auto runtime             = DirectRuntime(user_data, ShaderA);
		runtime.workgroup_counts = groups;
		Taken                  taken;
		TableReadAhead::Origin read;
		const bool             got = early.ahead.TakeAhead({early.submitted.get(), list.work[i], i + 1u}, early.taker,
		                                                   early.plan, runtime, taken.resources, taken.specialization, read);
		Check(got == (i == 0u), "a draw thread did not take an early result, or took a changed one");
		Check(!got || (SameAsDirect(early.plan, ShaderA, Table(i), taken) && early.ahead.Holds(read)),
		      "a draw thread took a wrong early result");
	}
	const auto sums = early.Sums();
	Check(sums.instead == 1u && sums.instead_changed == 1u && sums.wrong == 0u, "what a draw thread took was not counted");
}

// Switched off, as in the turns of mode 3, nothing is noted or handed over.
void TestEarlyOff() {
	EarlyCase early;
	Commands  list = Dispatches(1);
	list.Store();
	early.NoteAll(list);
	EarlyNotes::g_on = false;
	early.Note(list, 0);
	early.Submit(list);
	early.Look();
	EarlyNotes::g_on = true;
	const auto sums = early.Sums();
	Check(sums.looked == 1u && sums.same == 0u && sums.nothing == 0u, "the early look went on while it was off");
}

void TestEarlyLook() {
	const auto old    = std::exchange(g_early_look, 2);
	const auto was_on = EarlyNotes::g_on.exchange(true);
	TestEarlyRings();
	TestEarlyChanges();
	TestEarlyBehind();
	TestEarlyUnsetRegister();
	TestEarlyRecordedAgain();
	TestEarlySubmittedTwice();
	TestEarlyLateAndNotNoted();
	TestEarlyBadPackets();
	TestEarlyOff();
	for (const int mode: {1, 2}) {
		TestEarlyTakenOver(mode);
		TestEarlyInstead(mode);
	}
	g_early_look     = old;
	EarlyNotes::g_on = was_on;
}

} // namespace
