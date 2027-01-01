#include "graphics/guest_gpu/command_processor/guestMarkers.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/shader/shader.h"
#include "libs/agc.h"
#include "loader/symbolDatabase.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <optional>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

namespace Libs {
void InitAgcDriver_1(Loader::SymbolDatabase*);
}

namespace {

using namespace Libs::Graphics;

// A command buffer over a fixed packet array, laid out as titles pass it.
template <size_t N>
struct Packet {
	struct Layout {
		uint32_t* bottom;
		uint32_t* top;
		uint32_t* cursor_up;
		uint32_t* cursor_down;
		void*     callback;
		void*     user_data;
		uint32_t  reserved_dw;
	};

	Agc::CommandBuffer* Buf() { return reinterpret_cast<Agc::CommandBuffer*>(&layout); }

	std::array<uint32_t, N> dw {};
	Layout layout {dw.data(), dw.data() + N, dw.data(), dw.data() + N};
};

TEST(Agc, AcquireMemWritesBackInvalidatedGl2) {
	for (const auto [gcr, expected]: {std::pair {0x4123u, 0xc123u}, std::pair {0x0123u, 0x0123u}}) {
		Packet<8> dcb;
		Agc::AgcDcbAcquireMem(dcb.Buf(), 0, 0, gcr, nullptr, 0, 0);
		EXPECT_EQ(dcb.dw[7], expected);
	}
}

TEST(Agc, AcquireMemSetEnginePatchesOnlyEngineBit) {
	Loader::SymbolDatabase symbols;
	Libs::InitAgcDriver_1(&symbols);
	const auto* symbol = symbols.Find({"W0WEyog0f74", "Agc", "Agc", Loader::SymbolType::Func});
	ASSERT_NE(symbol, nullptr);
	using SetEngine = int(KYTY_SYSV_ABI*)(uint32_t*, uint8_t);
	const auto set_engine = reinterpret_cast<SetEngine>(symbol->vaddr);

	Packet<8> dcb;
	auto* cmd = Agc::AgcDcbAcquireMem(dcb.Buf(), 1, 0x40u, 0x100u, nullptr, 0, 400);
	auto expected = dcb.dw;
	for (uint8_t engine: {0, 1}) {
		expected[1] = 0x40u | (uint32_t{engine} << 31u);
		EXPECT_EQ(set_engine(cmd, engine), 0);
		EXPECT_EQ(dcb.dw, expected);
	}
	expected[0] = cmd[0] = 0xc0005900u; // REWIND
	EXPECT_EQ(set_engine(cmd, 0), static_cast<int>(0x8a6c000cu));
	EXPECT_EQ(dcb.dw, expected);
}

TEST(Agc, FixedPacketSizeExportsReturnBytes) {
	Loader::SymbolDatabase symbols;
	Libs::InitAgcDriver_1(&symbols);
	using GetSize = uint64_t(KYTY_SYSV_ABI*)();
	for (const auto [nid, bytes]: {std::pair {"da1Sm8-QDoU", 36u}, std::pair {"oz6zQq1JwCE", 36u},
	                               std::pair {"Y-5vneiBtzk", 8u}, std::pair {"0ZOG0jc9nRg", 8u},
	                               std::pair {"QIXCsbipds0", 8u}, std::pair {"+u6dKSLWM2o", 8u},
	                               std::pair {"hcIxS8pmXF4", 44u}, std::pair {"1tB0xkLNjcw", 44u},
	                               std::pair {"M0ttm8h7SKA", 28u}, std::pair {"PxKWV2fVAps", 16u},
	                               std::pair {"QhPDD513V0w", 12u}, std::pair {"aP1Ki9G3++4", 12u},
	                               std::pair {"ca4KPvp0qLQ", 12u}, std::pair {"j4emHHndCPY", 12u},
	                               std::pair {"mljzuGDZRQ4", 8u}, std::pair {"mStuvI0zOtc", 20u},
	                               std::pair {"pYoKs3lPy88", 64u}, std::pair {"r98I08t+LOg", 64u},
	                               std::pair {"rUuVjyR+Rd4", 20u}, std::pair {"KjPeVduz6jU", 20u},
	                               std::pair {"eCjKaqeeQ5s", 20u}}) {
		const auto* symbol = symbols.Find({nid, "Agc", "Agc", Loader::SymbolType::Func});
		ASSERT_NE(symbol, nullptr) << nid;
		EXPECT_EQ(reinterpret_cast<GetSize>(symbol->vaddr)(), bytes) << nid;
	}
}

TEST(Agc, PrimeUtcl2WritesPacketTheCpSkips) {
	Loader::SymbolDatabase symbols;
	Libs::InitAgcDriver_1(&symbols);
	using PrimeUtcl2    = uint32_t*(KYTY_SYSV_ABI*)(Agc::CommandBuffer*, uint8_t, uint8_t,
	                                                const volatile void*, uint32_t);
	const auto* address = reinterpret_cast<const volatile void*>(0x123456789abcull);
	for (const auto [nid, mode, word1]:
	     {std::tuple {"jt3pl7EN17o", 0xffu, 0x4000000au}, std::tuple {"szG7hz2yEhA", 0x2u, 0x2u}}) {
		const auto* symbol = symbols.Find({nid, "Agc", "Agc", Loader::SymbolType::Func});
		ASSERT_NE(symbol, nullptr) << nid;
		Packet<5> cb;
		EXPECT_EQ(
		    reinterpret_cast<PrimeUtcl2>(symbol->vaddr)(cb.Buf(), 0xfa, mode, address, 0xffffffffu),
		    cb.dw.data())
		    << nid;
		EXPECT_EQ(cb.dw, (std::array {0xc0035d00u, word1, 0x56788000u, 0x1234u, 0x3fffu})) << nid;
	}
	EXPECT_EQ(g_cp_op_func[Pm4::IT_PRIME_UTCL2], &CpOpNop);
	EXPECT_TRUE(g_cp_op_keeps_draw_window[Pm4::IT_PRIME_UTCL2]);
}

// What the guest orders dispatches with ends the window in which they may overlap.
TEST(ComputeOverlap, SynchronisationEndsTheWindow) {
	for (const auto opcode: {Pm4::IT_DISPATCH_DIRECT, Pm4::IT_DISPATCH_INDIRECT, Pm4::IT_SET_SH_REG,
	                         Pm4::IT_SET_SH_REG_INDIRECT, Pm4::IT_INDIRECT_BUFFER, Pm4::IT_NOP}) {
		EXPECT_TRUE(g_cp_op_keeps_draw_window[opcode]) << opcode;
	}
	for (const auto opcode:
	     {Pm4::IT_EVENT_WRITE, Pm4::IT_ACQUIRE_MEM, Pm4::IT_RELEASE_MEM, Pm4::IT_WAIT_REG_MEM,
	      Pm4::IT_WAIT_REG_MEM_64, Pm4::IT_MEM_SEMAPHORE, Pm4::IT_REWIND, Pm4::IT_PFP_SYNC_ME,
	      Pm4::IT_WRITE_DATA, Pm4::IT_DMA_DATA, Pm4::IT_COPY_DATA, Pm4::IT_COND_EXEC,
	      Pm4::IT_SET_PREDICATION}) {
		EXPECT_FALSE(g_cp_op_keeps_draw_window[opcode]) << opcode;
	}
}

TEST(ComputeOverlap, OnlyEarlierWindowsConflict) {
	using Cause = PerfDiag::ComputeBarrier;
	ComputeAccess reader, writer, address, gds, image_reader, image_writer, heap;
	reader.reads.Add(0x1000, 0x100);
	writer.writes.Add(0x10ff, 1);
	address.address_readers.push_back(1);
	gds.gds = true;
	image_reader.images_read.push_back(ImageId {7});
	image_writer.images_written.push_back(ImageId {7});
	heap.any_image = true;
	for (const auto& [first, second, cause]:
	     {std::tuple {&reader, &reader, std::optional<Cause> {}},
	      std::tuple {&reader, &writer, std::optional {Cause::Access}},
	      std::tuple {&writer, &writer, std::optional {Cause::Access}},
	      std::tuple {&address, &reader, std::optional<Cause> {}},
	      std::tuple {&address, &address, std::optional<Cause> {}},
	      std::tuple {&address, &writer, std::optional {Cause::Address}},
	      std::tuple {&gds, &gds, std::optional {Cause::Gds}},
	      std::tuple {&gds, &writer, std::optional<Cause> {}},
	      std::tuple {&image_reader, &image_writer, std::optional {Cause::Access}},
	      std::tuple {&heap, &image_writer, std::optional {Cause::Access}},
	      std::tuple {&heap, &image_reader, std::optional<Cause> {}}}) {
		for (const bool swapped: {false, true}) {
			const auto&  before = swapped ? *second : *first;
			const auto&  after  = swapped ? *first : *second;
			ComputeGroup group;
			group.Add(before, 1);
			EXPECT_FALSE(group.Conflict(after, 1).has_value());
			EXPECT_TRUE(group.Conflict(after, 2) == cause);
		}
	}

	// A dispatch that joins in a later window does not hide the ones before that window.
	ComputeAccess other;
	other.writes.Add(0x9000, 0x10);
	ComputeGroup group;
	group.Add(writer, 1);
	EXPECT_FALSE(group.Conflict(other, 2).has_value());
	group.Add(other, 2);
	EXPECT_FALSE(group.Conflict(other, 2).has_value());
	EXPECT_TRUE(group.Conflict(reader, 2) == Cause::Access);
	EXPECT_TRUE(group.Conflict(other, 3) == Cause::Access);
	group.Clear();
	EXPECT_FALSE(group.Conflict(reader, 4).has_value());

	// Nothing of a cleared group is left, even of one with more ranges than fit in place.
	ComputeAccess everything, probe;
	for (uint64_t i = 0; i < 20; ++i) {
		everything.reads.Add(0x10000 + i * 0x100, 0x10);
		everything.writes.Add(0x20000 + i * 0x100, 0x10);
	}
	everything.images_read.push_back(ImageId {7});
	everything.images_written.push_back(ImageId {8});
	everything.address_readers.push_back(1);
	everything.any_image = everything.gds = true;
	probe                                 = everything;
	for (uint64_t window = 5; window < 11; window += 3) {
		group.Add(everything, window);
		EXPECT_FALSE(group.Conflict(probe, window).has_value());
		EXPECT_TRUE(group.Conflict(probe, window + 1) == Cause::Access);
		group.Clear();
		EXPECT_FALSE(group.Conflict(probe, window + 2).has_value());
		EXPECT_TRUE(group.Earlier().reads.Empty() && group.Earlier().writes.Empty() &&
		            group.Earlier().address_readers.empty() && !group.Earlier().gds);
	}
	probe.Clear();
	EXPECT_FALSE(probe.Conflict(everything).has_value());
}

TEST(Turns, TwentySecondsEach) {
	Turns turns;
	for (const auto [seconds, on]: {std::pair {40, true}, {59, true}, {60, false}, {79, false}, {80, true}}) {
		EXPECT_EQ(turns.Next(seconds), on) << seconds;
	}
}

// What PFP_SYNC_ME and indirect dispatches leave between dispatches with KYTY_DISPATCH_ORDER=1.
TEST(DispatchOrder, OnlyKnownDependencesKeepTheOrder) {
	using Cause      = PerfDiag::ComputeBarrier;
	using Why        = PerfDiag::SoftOrder;
	const auto saved = std::exchange(DispatchOrder::s_mode, 1);
	ComputeAccess reader, writer, address, gds, image_reader, image_writer, tile, heap;
	reader.reads.Add(0x1000, 0x100);
	writer.writes.Add(0x10ff, 1);
	address.address_readers.push_back(1);
	gds.gds = true;
	image_reader.images_read.push_back(ImageId {7});
	image_writer.images_written.push_back(ImageId {7});
	tile.images_read.push_back(ImageId {7});
	tile.images_written.push_back(ImageId {7});
	heap.any_image  = true;
	ComputeAccess mip = tile; // Writes one level of the image and reads another.
	mip.images_only_read.push_back(ImageId {7});
	for (const auto& [first, second, why]:
	     {std::tuple {&mip, &mip, Why::Images}, std::tuple {&mip, &tile, Why::Images},
	      std::tuple {&reader, &reader, Why::None}, std::tuple {&reader, &writer, Why::Bytes},
	      std::tuple {&writer, &writer, Why::Bytes}, std::tuple {&address, &reader, Why::None},
	      std::tuple {&address, &writer, Why::Address}, std::tuple {&address, &image_writer, Why::None},
	      std::tuple {&gds, &gds, Why::Gds}, std::tuple {&gds, &writer, Why::None},
	      std::tuple {&image_writer, &image_writer, Why::None}, std::tuple {&tile, &tile, Why::None},
	      std::tuple {&tile, &image_writer, Why::None}, std::tuple {&image_reader, &image_writer, Why::Images},
	      std::tuple {&image_reader, &tile, Why::Images}, std::tuple {&heap, &tile, Why::Heap},
	      std::tuple {&heap, &image_reader, Why::None}}) {
		for (const bool swapped: {false, true}) {
			const auto&  before = swapped ? *second : *first;
			const auto&  after  = swapped ? *first : *second;
			ComputeGroup group;
			group.Add(before, 1, 1);
			EXPECT_FALSE(group.Conflict(after, 1, 1).has_value());
			EXPECT_FALSE(group.HasBefore());
			// Only the draw window ends.
			EXPECT_EQ(group.Conflict(after, 2, 1).has_value(), why != Why::None);
			EXPECT_TRUE(group.HasBefore() && group.Before().SoftConflict(after) == why);
			// What orders them ends too.
			EXPECT_TRUE(group.Conflict(after, 3, 2) == before.Conflict(after));
			EXPECT_FALSE(group.HasBefore());
			// Behind an indirect dispatch, in one window.
			group.Clear();
			group.Add(before, 4, 3);
			group.Soften();
			EXPECT_EQ(group.Conflict(after, 4, 3).has_value(), why != Why::None);
		}
	}

	// In one window the guest lets a reader and a writer of an image run together. A later writer waits for the reader.
	ComputeGroup group;
	group.Add(image_reader, 1, 1);
	group.Add(image_writer, 1, 1);
	EXPECT_TRUE(group.Conflict(image_writer, 2, 1) == Cause::Access);
	// Those behind an indirect dispatch are not compared with each other, and nothing of a cleared group is left.
	group.Clear();
	EXPECT_FALSE(group.Conflict(image_writer, 2, 1).has_value());
	group.Add(reader, 2, 1);
	group.Soften();
	group.Add(gds, 2, 1);
	EXPECT_FALSE(group.Conflict(gds, 2, 1).has_value());
	EXPECT_TRUE(group.Conflict(writer, 2, 1) == Cause::Access);
	EXPECT_FALSE(group.Writes(0x10ff, 1));
	group.Add(writer, 2, 1);
	EXPECT_TRUE(group.Writes(0x10ff, 1));
	group.Soften();
	EXPECT_TRUE(group.Writes(0x10ff, 1));
	group.Clear();
	EXPECT_FALSE(group.Writes(0x10ff, 1) || group.HasBefore());
	group.Soften(); // Nothing to compare with.
	EXPECT_FALSE(group.HasBefore());
	DispatchOrder::s_mode = saved;
}

// Random dispatches: each pair by the window and the order between them.
TEST(DispatchOrder, RandomDispatchesWaitAsOneByOne) {
	struct Dispatch {
		ComputeAccess access;
		uint64_t      window = 0, order = 0;
		uint32_t      piece  = 0;
	};
	const auto            saved = std::exchange(DispatchOrder::s_mode, 1);
	std::mt19937          random(2);
	std::vector<Dispatch> recorded;
	ComputeGroup          group;
	uint64_t              window = 1, order = 1;
	uint32_t              piece = 0, waits = 0, joins = 0;
	for (uint32_t step = 0; step < 6000; ++step) {
		const auto end = random() % 6u;
		window += end < 2u ? 1u : 0u;
		order += end == 0u ? 1u : 0u;
		Dispatch now {.window = window, .order = order, .piece = piece};
		for (uint32_t i = 0, count = random() % 3u; i < count; ++i) {
			(random() % 3u == 0 ? now.access.writes : now.access.reads).Add(random() % 0x4000u, 1u + random() % 0x40u);
		}
		for (uint32_t image = 0; image < 4; ++image) {
			const auto use = random() % 8u;
			if (use == 0 || use == 2) now.access.images_read.push_back(ImageId {image});
			if (use == 1 || use == 2) now.access.images_written.push_back(ImageId {image});
		}
		now.access.any_image = random() % 16u == 0;
		now.access.gds       = random() % 16u == 0;
		if (random() % 16u == 0) now.access.address_readers.push_back(step);
		const bool expected = std::ranges::any_of(recorded, [&](const Dispatch& earlier) {
			if (earlier.order != order) return earlier.access.Conflict(now.access).has_value();
			if (earlier.window == window && earlier.piece == piece) return false;
			ComputeAccess one = earlier.access;
			one.NoteOnlyRead(earlier.access);
			return one.SoftConflict(now.access) != PerfDiag::SoftOrder::None;
		});
		ASSERT_EQ(group.Conflict(now.access, window, order).has_value(), expected) << step;
		if (expected) {
			group.Clear();
			recorded.clear();
		}
		(expected ? waits : joins)++;
		group.Add(now.access, window, order);
		recorded.push_back(std::move(now));
		if (random() % 8u == 0) {
			group.Soften();
			piece++;
		}
	}
	EXPECT_TRUE(waits > 200 && joins > 200);
	DispatchOrder::s_mode = saved;
}

// Every range of every dispatch of an earlier window, one by one.
TEST(ComputeOverlap, RandomRangesConflictAsOneByOne) {
	using Range = std::pair<uint64_t, uint64_t>;
	struct Dispatch {
		std::vector<Range> ranges[2]; // Reads, writes.
		uint64_t           window = 0;
	};
	std::mt19937          random(1);
	std::vector<Dispatch> recorded;
	ComputeGroup          group;
	uint64_t              window    = 1;
	uint32_t              conflicts = 0, joined = 0;
	for (uint32_t step = 0; step < 4000; ++step) {
		window += random() % 4u == 0 ? 1u : 0u;
		Dispatch      now {.window = window};
		ComputeAccess access;
		for (uint32_t i = 0, count = random() % 5u; i < count; ++i) {
			const uint64_t begin   = random() % 0x8000u;
			const uint64_t size    = 1u + random() % 0x40u;
			const bool     written = random() % 3u == 0;
			now.ranges[written].emplace_back(begin, begin + size);
			(written ? access.writes : access.reads).Add(begin, size);
		}
		const auto meet = [](const std::vector<Range>& a, const std::vector<Range>& b) {
			return std::ranges::any_of(a, [&](const Range& x) {
				return std::ranges::any_of(
				    b, [&](const Range& y) { return x.first < y.second && y.first < x.second; });
			});
		};
		const bool expected = std::ranges::any_of(recorded, [&](const Dispatch& other) {
			return other.window != window && (meet(other.ranges[1], now.ranges[0]) ||
			                                  meet(other.ranges[1], now.ranges[1]) ||
			                                  meet(other.ranges[0], now.ranges[1]));
		});
		ASSERT_EQ(group.Conflict(access, window).has_value(), expected) << step;
		if (expected) {
			group.Clear();
			recorded.clear();
		}
		(expected ? conflicts : joined)++;
		group.Add(access, window);
		recorded.push_back(std::move(now));
	}
	EXPECT_TRUE(conflicts > 100 && joined > 100);
}

TEST(Agc, AcquireMemDbFlushIsGlobal) {
	const auto* base = reinterpret_cast<const volatile void*>(0x12345600);
	for (const auto [gcr, expected]: {std::pair {0x910au, 0x8101u}, std::pair {0x500bu, 0xc001u},
	                                  std::pair {0x1108u, 0x0100u}}) {
		Packet<8> dcb;
		Agc::AgcDcbAcquireMem(dcb.Buf(), 1, 0x04000040u, gcr, base, 0x100, 400);
		EXPECT_EQ(dcb.dw, (std::array<uint32_t, 8> {0xc0065800u, 0x84004040u, 0xfffffffeu, 0xffu, 1u,
		                                            0u, 0x19u, expected}));
	}
}

TEST(Agc, SetIndexCountWritesZeroAsOne) {
	for (const auto [count, expected]: {std::pair {0u, 1u}, std::pair {5u, 5u}}) {
		Packet<2> dcb;
		Agc::AgcDcbSetIndexCount(dcb.Buf(), count);
		EXPECT_EQ(dcb.dw, (std::array<uint32_t, 2> {0xc0001300u, expected}));
	}
}

TEST(Agc, CondExecWritesAnyArguments) {
	Packet<5> null_large;
	EXPECT_EQ(Agc::AgcDcbCondExec(null_large.Buf(), nullptr, 0x4005u), null_large.dw.data());
	EXPECT_EQ(null_large.dw, (std::array<uint32_t, 5> {0xc0032200u, 0u, 0u, 0u, 5u}));
	Packet<5> unaligned;
	Agc::AgcDcbCondExec(unaligned.Buf(), reinterpret_cast<const volatile uint32_t*>(0x1234561002ull), 7u);
	EXPECT_EQ(unaligned.dw, (std::array<uint32_t, 5> {0xc0032200u, 0x34561000u, 0x12u, 0u, 7u}));
}

TEST(Agc, CondExecPatchesWrapWithoutArgumentChecks) {
	std::array<uint32_t, 5> cmd {0xc0032200u, ~0u, ~0u, 0u, 0xffffc000u};
	const auto at = [&cmd](uintptr_t dwords) {
		return reinterpret_cast<const volatile uint32_t*>(reinterpret_cast<uintptr_t>(cmd.data()) + dwords * 4u);
	};
	const auto*    unaligned = reinterpret_cast<const volatile uint32_t*>(0x1234561002ull);
	constexpr auto invalid   = static_cast<int>(0x8a6c000cu);
	EXPECT_EQ(Agc::AgcCondExecPatchSetEnd(cmd.data(), at(3)), 0);
	EXPECT_EQ(cmd[4], 0xffffc000u | 0x3ffeu);
	EXPECT_EQ(Agc::AgcCondExecPatchSetEnd(cmd.data(), at(5 + 0x4001)), 0);
	EXPECT_EQ(cmd[4], 0xffffc000u | 1u);
	EXPECT_EQ(Agc::AgcCondExecPatchSetCommandAddress(cmd.data(), nullptr), 0);
	EXPECT_EQ((std::array {cmd[1], cmd[2]}), (std::array {3u, 0u}));
	EXPECT_EQ(Agc::AgcCondExecPatchSetCommandAddress(cmd.data(), unaligned), 0);
	EXPECT_EQ((std::array {cmd[1], cmd[2]}), (std::array {0x34561003u, 0x12u}));

	cmd[0] = 0xc0031000u;
	EXPECT_EQ(Agc::AgcCondExecPatchSetEnd(cmd.data(), at(9)), invalid);
	EXPECT_EQ(Agc::AgcCondExecPatchSetCommandAddress(cmd.data(), at(9)), invalid);
	EXPECT_EQ(cmd, (std::array<uint32_t, 5> {0xc0031000u, 0x34561003u, 0x12u, 0u, 0xffffc001u}));
}

TEST(Agc, EqAccessorsDecodeEventData) {
	const Libs::LibKernel::EventQueue::KernelEvent ev {
	    .filter = Libs::LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS, .data = 0x7654321ll << 16 | 0x21};
	EXPECT_EQ(AgcDriver::AgcDriverGetEqEventType(&ev), 0x43210021);
	EXPECT_EQ(AgcDriver::AgcDriverGetEqContextId(&ev), 0x7654321u);
}

TEST(Agc, BranchLeavesNullTargetSlotsZero) {
	const auto* then_target = reinterpret_cast<const volatile uint32_t*>(0x1234567898ull);
	Packet<14> dcb;
	Agc::AgcCbBranch(dcb.Buf(), 1, 3, nullptr, 0, 0, 1, then_target, 0x10u, 2, nullptr, 0x20u);
	EXPECT_EQ(dcb.dw, (std::array<uint32_t, 14> {0xc00c3f00u, 0x301u, 0u, 0u, 0u, 0u, 0u, 0u,
	                                             0x34567898u, 0x12u, 0x10000010u, 0u, 0u, 0u}));
}

TEST(Agc, SetShRegistersDirectSizeIsTwelveBytesPerRegister) {
	Loader::SymbolDatabase symbols;
	Libs::InitAgcDriver_1(&symbols);
	using GetSize      = uint32_t(KYTY_SYSV_ABI*)(uint32_t);
	const auto* symbol = symbols.Find({"yUBESvCCJ4I", "Agc", "Agc", Loader::SymbolType::Func});
	ASSERT_NE(symbol, nullptr);
	const auto get_size = reinterpret_cast<GetSize>(symbol->vaddr);
	for (const auto [count, bytes]: {std::pair {0u, 0u}, std::pair {1u, 12u},
	                                 std::pair {0x15555556u, 8u},
	                                 std::pair {0xffffffffu, 0xfffffff4u}}) {
		EXPECT_EQ(get_size(count), bytes) << count;
	}
}

TEST(Agc, SetShRegistersDirectSizeCoversTheWriter) {
	// No offset is its predecessor + 1, so every register takes its own three-dword packet.
	const std::array<ShaderRegister, 4> scattered {
	    {{0x12u, 1u}, {0x11u, 2u}, {0x20u, 3u}, {0xffffu, 4u}}};
	Packet<12> packet;
	Agc::AgcCbSetShRegistersDirect(packet.Buf(), scattered.data(), scattered.size());
	const auto bytes = static_cast<uint32_t>(packet.layout.cursor_up - packet.dw.data()) * 4u;
	EXPECT_EQ(bytes, Agc::AgcCbSetShRegistersDirectGetSize(scattered.size()));
}

TEST(Agc, DebugRaiseExceptionFails) {
	EXPECT_EQ(Agc::AgcDebugRaiseException(0), static_cast<int>(0x8a6d0003u));
}

TEST(Agc, AgrSubmitFailsWithoutSubmitting) {
	EXPECT_EQ(AgcDriver::AgcDriverAgrSubmit(), static_cast<int>(0x8a6d0003u));
	Loader::SymbolDatabase symbols;
	Libs::InitAgcDriver_1(&symbols);
	for (const char* nid: {"AhGvpITrf4M", "+T8Xo6LtFJI"}) {
		const auto* func = symbols.FindByNid(nid, Loader::SymbolType::Func);
		ASSERT_NE(func, nullptr);
		EXPECT_EQ(func->vaddr, reinterpret_cast<uint64_t>(&AgcDriver::AgcDriverAgrSubmit));
	}
}

TEST(Agc, EmptyMultiSubmitsFail) {
	constexpr auto empty = static_cast<int>(0x8a6d0109u);
	EXPECT_EQ(AgcDriver::AgcDriverSubmitMultiDcbs(nullptr, nullptr, 0), empty);
	EXPECT_EQ(AgcDriver::AgcDriverSubmitMultiCommandBuffers(nullptr, nullptr, nullptr, 0), empty);
	EXPECT_EQ(AgcDriver::AgcDriverSubmitMultiAcbs(0, nullptr, nullptr, 0), empty);
}

TEST(Agc, RegisterWorkloadStreamChecksRegistrationFirst) {
	EXPECT_EQ(Agc::AgcDriverRegisterWorkloadStream(5, "x"), 0);
	EXPECT_EQ(Agc::AgcDriverRegisterWorkloadStream(5, nullptr), static_cast<int>(0x8a6c0033u));
	EXPECT_EQ(Agc::AgcDriverRegisterWorkloadStream(6, nullptr), static_cast<int>(0x8a6c0035u));
}

TEST(Agc, WorkloadBlocksMatchDriver) {
	Loader::SymbolDatabase symbols;
	Libs::InitAgcDriver_1(&symbols);
	using Active =
	    uint32_t*(KYTY_SYSV_ABI*)(Agc::CommandBuffer*, uint32_t, const uint32_t*, uint32_t);
	using Complete  = uint32_t*(KYTY_SYSV_ABI*)(Agc::CommandBuffer*, uint32_t, uint32_t);
	const auto find = [&](const char* nid) {
		const auto* symbol = symbols.Find({nid, "Agc", "Agc", Loader::SymbolType::Func});
		return symbol == nullptr ? 0 : symbol->vaddr;
	};
	ASSERT_EQ(Agc::AgcDriverRegisterWorkloadStream(3, "x"), 0);
	const std::array<uint32_t, 2> ids {0, 33};
	for (const auto [active_nid, complete_nid, r, pfp]:
	     {std::tuple {"LFSPFmGc9Hg", "hEK26Wdny6s", 4u, 0x40000000u},
	      std::tuple {"rVOmPz2RBlg", "opR1JeJZCBU", 0u, 0u}}) {
		ASSERT_NE(find(active_nid), 0u) << active_nid;
		ASSERT_NE(find(complete_nid), 0u) << complete_nid;
		Packet<18> active;
		EXPECT_EQ(reinterpret_cast<Active>(find(active_nid))(active.Buf(), 3, ids.data(), 2),
		          active.dw.data());
		const auto lo = active.dw[11];
		const auto hi = active.dw[12];
		EXPECT_NE(lo | hi, 0u) << active_nid;
		EXPECT_EQ(active.dw, (std::array<uint32_t, 18> {0xc0027900u | r, 0x342u, 0xcc000003u, 1u,
		                                                0xc0033700u | r, 0x06010000u, 0xc343u, 0u,
		                                                2u, 0xc0071e00u, pfp | 0x267u, lo, hi, 1u,
		                                                2u, 0u, 0u, 0u}))
		    << active_nid;
		Packet<12> complete;
		EXPECT_EQ(reinterpret_cast<Complete>(find(complete_nid))(complete.Buf(), 3, 33),
		          complete.dw.data());
		EXPECT_EQ(complete.dw, (std::array<uint32_t, 12> {0xc0017900u | r, 0x342u, 0xcd000423u,
		                                                  0xc0071e00u, pfp | 0x275u, lo, hi,
		                                                  0xffffffffu, 0xfffffffdu, 0u, 0u, 0u}))
		    << complete_nid;
	}
}

// The guest sizes its buffers by these, so a set marker takes what a push takes.
TEST(Agc, MarkersKeepTheirSizes) {
	const auto saved = std::exchange(Libs::Graphics::g_guest_markers, true);
	for (const auto [marker, code]:
	     {std::pair {&Agc::AgcDcbPushMarker, Pm4::R_PUSH_MARKER},
	      std::pair {&Agc::AgcAcbPushMarker, Pm4::R_PUSH_MARKER},
	      std::pair {&Agc::AgcDcbSetMarker, Pm4::R_SET_MARKER},
	      std::pair {&Agc::AgcAcbSetMarker, Pm4::R_SET_MARKER}}) {
		// With its end the text is one word, then two.
		for (const auto [text, words]: {std::pair {"abc", 2u}, std::pair {"abcd", 3u}, std::pair {"", 2u}}) {
			Packet<4> cb;
			EXPECT_EQ(marker(cb.Buf(), text, 0), cb.dw.data());
			EXPECT_EQ(cb.dw[0], KYTY_PM4(words, Pm4::IT_NOP, code)) << text;
			EXPECT_EQ(cb.layout.cursor_up, cb.dw.data() + words) << text;
		}
	}
	Packet<2> pop;
	Agc::AgcDcbPopMarker(pop.Buf());
	EXPECT_EQ(pop.dw[0], KYTY_PM4(2, Pm4::IT_NOP, Pm4::R_POP_MARKER));

	// Unless somebody reads them, nothing is written and the buffer stays where it was.
	Libs::Graphics::g_guest_markers = false;
	for (const auto marker: {&Agc::AgcDcbPushMarker, &Agc::AgcAcbPushMarker, &Agc::AgcDcbSetMarker, &Agc::AgcAcbSetMarker}) {
		Packet<4> cb;
		EXPECT_EQ(marker(cb.Buf(), "abc", 0), cb.dw.data());
		EXPECT_EQ(cb.dw, (std::array<uint32_t, 4> {}));
		EXPECT_EQ(cb.layout.cursor_up, cb.dw.data());
	}
	Packet<2> no_pop;
	EXPECT_EQ(Agc::AgcDcbPopMarker(no_pop.Buf()), no_pop.dw.data());
	EXPECT_EQ(no_pop.dw, (std::array<uint32_t, 2> {}));
	EXPECT_EQ(no_pop.layout.cursor_up, no_pop.dw.data());
	Libs::Graphics::g_guest_markers = saved;
}

TEST(Agc, IndexedMultiDrawsAreTagged) {
	Packet<15> instanced;
	EXPECT_EQ(Agc::AgcDcbDrawIndexMultiInstanced(instanced.Buf(), 2, reinterpret_cast<const volatile void*>(0x1000),
	                                              reinterpret_cast<const volatile void*>(0x2000), 0, 0),
	          instanced.dw.data());
	EXPECT_EQ(instanced.dw, (std::array<uint32_t, 15> {0xc0017904u, 0x342u, 0xc6000006u, 0xc0073a00u, 2u, 0x1000u, 0u,
	                                                   1u, 0x2000u, 0u, 0u, 0x80u, 0xc0017904u, 0x342u, 0xc6000000u}));
	EXPECT_EQ(Agc::AgcDcbDrawIndexMultiInstancedGetSize(), 60u);
	EXPECT_TRUE(Agc::AgcIsInternalDataPacket(instanced.dw[0], &instanced.dw[1]));

	Packet<16> indirect;
	EXPECT_EQ(Agc::AgcDcbDrawIndexIndirectMulti(indirect.Buf(), 0x10u, 1, 2, nullptr, 0x20u, 0), indirect.dw.data());
	const auto& dw = indirect.dw;
	EXPECT_EQ((std::array {dw[0], dw[1], dw[2], dw[3], dw[13], dw[14], dw[15]}),
	          (std::array<uint32_t, 7> {0xc0017904u, 0x342u, 0xc6000005u, 0xc0083800u, 0xc0017904u, 0x342u, 0xc6000000u}));
	EXPECT_TRUE(Agc::AgcIsInternalDataPacket(dw[0], &dw[1]));
}

TEST(Agc, JumpPatchSetTargetKeepsLowBitsAndWritesHighDword) {
	std::array<uint32_t, 4> jump {0xc0023f00u, 3u, 0xffff0000u, 0x12300000u};
	EXPECT_EQ(Agc::AgcJumpPatchSetTarget(jump.data(), reinterpret_cast<const volatile uint32_t*>(0x123456789abcull),
	                                      0x10u),
	          0);
	EXPECT_EQ(jump, (std::array<uint32_t, 4> {0xc0023f00u, 0x56789abfu, 0x1234u, 0x12300010u}));
}

TEST(Agc, AcbUserDataHasNoR) {
	uint64_t   label = 0;
	Packet<16> dcb;
	Packet<16> acb;
	Agc::AgcDcbWaitRegMem(dcb.Buf(), 1, 3, 0, 0, &label, 1, ~0ull, 400);
	Agc::AgcAcbWaitRegMem(acb.Buf(), 1, 3, 0, &label, 1, ~0ull, 400);
	EXPECT_EQ((std::array {dcb.dw[0], dcb.dw[13], acb.dw[0], acb.dw[13]}),
	          (std::array {0xc0027904u, 0xc0017904u, 0xc0027900u, 0xc0017900u}));
	dcb.dw[0] = acb.dw[0];
	dcb.dw[13] = acb.dw[13];
	EXPECT_EQ(acb.dw, dcb.dw);
	EXPECT_EQ(Agc::AgcWaitRegMemPatchReference(acb.dw.data(), 2), 0);

	Packet<11> semaphore;
	Agc::AgcAcbMemSemaphore(semaphore.Buf(), &label, 0, 0, 7);
	EXPECT_EQ((std::array {semaphore.dw[0], semaphore.dw[8]}), (std::array {0xc0027900u, 0xc0017900u}));
}

TEST(AgcDeathTest, DrawIndirectMultiNeedsABuffer) {
	EXPECT_DEATH(Agc::AgcDcbDrawIndirectMulti(nullptr, 0, 0, 0, nullptr, 0, 0), "");
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
