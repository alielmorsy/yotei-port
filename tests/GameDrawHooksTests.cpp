#include "common/abi.h"
#include "loader/gameDrawHooks.h"

#include <gtest/gtest.h>
#include <xbyak/xbyak.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace Hooks = Loader::GameDrawHooks;
using Hooks::Context;
using Hooks::Kind;
using namespace Xbyak::util;

// Made-up functions that begin as compilers begin them: push rbp; mov rbp, rsp; push r15, r14, r13, r12, rbx, rax.
constexpr std::string_view Start = "554889e541574156415541545350";

struct State {
	uint64_t gpr[14]; // All but rsp and r15, which holds the address of this.
	uint64_t flags;
	uint64_t stack; // The argument behind the return address.
	alignas(32) uint8_t ymm[16][32];
};
const std::array<Xbyak::Reg64, 14> Registers {rax, rcx, rdx, rbx, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14};

struct Code: Xbyak::CodeGenerator {
	Code(): Xbyak::CodeGenerator(0x8000) {
		// Notes what it is called with, and returns with other flags and the vectors turned around.
		probe = Function([&] {
			mov(r15, reinterpret_cast<uint64_t>(&seen));
			pushfq();
			pop(r14);
			mov(ptr[r15 + offsetof(State, flags)], r14);
			mov(r14, ptr[rbp + 16]);
			mov(ptr[r15 + offsetof(State, stack)], r14);
			// r12 to r15, rbx and rbp are on the stack, from rbp down.
			mov(r14, ptr[rbp]);
			mov(ptr[r15 + 4 * 8], r14);
			mov(ptr[r15 + 0 * 8], rax);
			mov(ptr[r15 + 1 * 8], rcx);
			mov(ptr[r15 + 2 * 8], rdx);
			mov(ptr[r15 + 3 * 8], rbx);
			mov(ptr[r15 + 5 * 8], rsi);
			mov(ptr[r15 + 6 * 8], rdi);
			mov(ptr[r15 + 7 * 8], r8);
			mov(ptr[r15 + 8 * 8], r9);
			mov(ptr[r15 + 9 * 8], r10);
			mov(ptr[r15 + 10 * 8], r11);
			mov(ptr[r15 + 11 * 8], r12);
			mov(ptr[r15 + 12 * 8], r13);
			mov(r14, ptr[rbp - 16]);
			mov(ptr[r15 + 13 * 8], r14);
			for (int i = 0; i < 16; ++i) {
				vmovups(ptr[r15 + static_cast<uint32_t>(offsetof(State, ymm)) + i * 32], Xbyak::Ymm(i));
			}
			for (int i = 0; i < 8; ++i) {
				vmovaps(ymm8, Xbyak::Ymm(i));
				vmovups(Xbyak::Ymm(i), ptr[r15 + static_cast<uint32_t>(offsetof(State, ymm)) + (15 - i) * 32]);
			}
			mov(rax, 0x1111222233334444);
			mov(rdx, 0x5555666677778888);
			mov(rcx, 0x7fffffffffffffff);
			add(rcx, 1); // Overflow and sign.
			stc();
		});
		// Loads everything from `in`, calls the probe and stores everything in `out`.
		call_probe = getCurr<void(KYTY_SYSV_ABI*)()>();
		for (const auto& reg: {rbx, rbp, r12, r13, r14, r15}) push(reg);
		mov(r15, reinterpret_cast<uint64_t>(&in));
		push(qword[r15 + offsetof(State, stack)]);
		for (int i = 0; i < 16; ++i) {
			vmovups(Xbyak::Ymm(i), ptr[r15 + static_cast<uint32_t>(offsetof(State, ymm)) + i * 32]);
		}
		push(qword[r15 + offsetof(State, flags)]);
		for (size_t i = 0; i < Registers.size(); ++i) mov(Registers[i], ptr[r15 + static_cast<uint32_t>(i) * 8]);
		popfq();
		call(probe);
		mov(r15, reinterpret_cast<uint64_t>(&out));
		for (size_t i = 0; i < Registers.size(); ++i) mov(ptr[r15 + static_cast<uint32_t>(i) * 8], Registers[i]);
		pushfq();
		pop(rax);
		mov(ptr[r15 + offsetof(State, flags)], rax);
		for (int i = 0; i < 16; ++i) {
			vmovups(ptr[r15 + static_cast<uint32_t>(offsetof(State, ymm)) + i * 32], Xbyak::Ymm(i));
		}
		pop(rax);
		mov(ptr[r15 + offsetof(State, stack)], rax);
		for (const auto& reg: {r15, r14, r13, r12, rbp, rbx}) pop(reg);
		vzeroupper();
		ret();

		// rsi: the context, rcx: the mesh. Puts a draw packet behind the cursor.
		draw = Function([&] {
			mov(rax, ptr[rsi + Context::Cursor]);
			mov(dword[rax], 0xc0042700);
			add(rax, 24);
			mov(ptr[rsi + Context::Cursor], rax);
		});
		shadow_job = Function([&] { call(draw); });
		unknown    = Function([&] { xor_(eax, eax); });
		// As c41900 of the game: ends with a jump to a function that jumps to another hooked one, which then
		// returns from the same place of the stack for both.
		target = Function([&] { mov(eax, edi); });
		align(16);
		const auto* helper = getCurr();
		add(edi, 1);
		jmp(target);
		align(16);
		tail_job = const_cast<uint8_t*>(getCurr());
		Enter();
		Restore();
		jmp(helper);
		// Two that jump to each other edi times.
		Xbyak::Label to_second, end;
		align(16);
		first = const_cast<uint8_t*>(getCurr());
		Enter();
		Restore();
		add(esi, 3);
		sub(edi, 1);
		jb(end, T_NEAR);
		jmp(to_second, T_NEAR);
		align(16);
		L(to_second);
		second = const_cast<uint8_t*>(getCurr());
		Enter();
		Restore();
		add(esi, 5);
		sub(edi, 1);
		jb(end, T_NEAR);
		jmp(first);
		L(end);
		mov(eax, esi);
		ret();
		// Never returns: goes back to where its caller was, as longjmp does.
		Xbyak::Label landing;
		gives_up = Function([&] {
			mov(rsp, rdi);
			jmp(landing, T_NEAR);
		});
		align(16);
		call_gives_up = const_cast<uint8_t*>(getCurr());
		Enter();
		mov(rdi, rsp);
		call(gives_up);
		L(landing);
		mov(edi, 41);
		call(tail_job); // At the place of the one that gave up.
		Return();
		// fib(edi), to have many at once that have not returned.
		Xbyak::Label again, small, done;
		fib = const_cast<uint8_t*>(getCurr());
		Enter();
		mov(ebx, edi);
		cmp(ebx, 2);
		jb(small, T_NEAR);
		lea(edi, ptr[rbx - 1]);
		call(fib);
		mov(r12d, eax);
		lea(edi, ptr[rbx - 2]);
		call(fib);
		add(eax, r12d);
		jmp(done, T_NEAR);
		L(small);
		mov(eax, ebx);
		L(done);
		Return();
	}
	void Enter() {
		push(rbp);
		mov(rbp, rsp);
		for (const auto& reg: {r15, r14, r13, r12, rbx, rax}) push(reg);
	}
	void Restore() { // Changes no flag, as lea and pop do not.
		lea(rsp, ptr[rsp + 8]);
		for (const auto& reg: {rbx, r12, r13, r14, r15, rbp}) pop(reg);
	}
	void Return() {
		Restore();
		ret();
	}
	template <typename Body>
	uint8_t* Function(const Body& body) {
		align(16);
		auto* start = const_cast<uint8_t*>(getCurr());
		Enter();
		body();
		Return();
		return start;
	}
	[[nodiscard]] uint64_t Offset(const uint8_t* function) const { return static_cast<uint64_t>(function - getCode()); }

	State          in {}, seen {}, out {};
	uint8_t *probe = nullptr, *draw = nullptr, *shadow_job = nullptr, *unknown = nullptr, *fib = nullptr;
	uint8_t *target = nullptr, *tail_job = nullptr, *first = nullptr, *second = nullptr, *gives_up = nullptr, *call_gives_up = nullptr;
	void(KYTY_SYSV_ABI* call_probe)() = nullptr;
};

std::vector<std::string> g_lines;

// The game's own flags: carry, parity, adjust, zero, sign, overflow.
constexpr uint64_t Flags = 0x8d5;

// One after the other in a single program, as the hooks go in once.
TEST(GameDrawHooks, LeaveNoTraceAndCount) {
	static Code code;
	for (size_t i = 0; i < Registers.size(); ++i) code.in.gpr[i] = 0x0123456789abcdef * (i + 3);
	for (size_t i = 0; i < sizeof(code.in.ymm); ++i) code.in.ymm[i / 32][i % 32] = static_cast<uint8_t>(i * 7 + i / 32);
	code.in.stack = 0xfeedfacecafebeef;

	const auto run = [&](uint64_t flags) {
		code.in.flags = flags | 0x202;
		code.seen     = {};
		code.out      = {};
		code.call_probe();
		return std::array {code.seen, code.out};
	};
	constexpr std::array<uint64_t, 4> all_flags {0, Flags, 0x801, 0x0d4};
	std::vector<std::array<State, 2>> plain;
	for (const auto flags: all_flags) plain.push_back(run(flags));

	const std::vector<Hooks::Site> sites {{code.Offset(code.probe), Start, "probe"},
	                                      {code.Offset(code.draw), Start, "draw", Kind::Draw},
	                                      {code.Offset(code.shadow_job), Start, "shadow job", Kind::Shadow},
	                                      {code.Offset(code.unknown), "554889e541574156415541545351", "unknown"},
	                                      {code.Offset(code.fib), Start, "fib"},
	                                      {code.Offset(code.unknown), Start, "second level", Kind::Plain, 2},
	                                      {code.Offset(code.target), Start, "target"},
	                                      {code.Offset(code.tail_job), Start, "tail job"},
	                                      {code.Offset(code.first), Start, "first"},
	                                      {code.Offset(code.second), Start, "second"},
	                                      {code.Offset(code.gives_up), Start, "gives up"}};
	static Xbyak::CodeGenerator area(Hooks::AreaSize(sites.size()));
	auto*                       program = const_cast<uint8_t*>(code.getCode());
	const Hooks::Host           host {
	    .log  = [](std::string_view line) { g_lines.emplace_back(line); },
	    .read = [](uint64_t vaddr, void* data, uint64_t size) {
            std::memcpy(data, reinterpret_cast<const void*>(vaddr), size);
            return true;
        },
	    .thread_name = [] { return std::string("tester"); }};
	EXPECT_EQ(Hooks::Install(program, code.getSize(), sites, 0, const_cast<uint8_t*>(area.getCode()),
	                         Hooks::AreaSize(sites.size()), host), 0u);
	EXPECT_FALSE(Hooks::g_on);
	ASSERT_EQ(Hooks::Install(program, code.getSize(), sites, 1, const_cast<uint8_t*>(area.getCode()),
	                         Hooks::AreaSize(sites.size()), host), 9u);
	EXPECT_TRUE(Hooks::g_on);
	ASSERT_EQ(g_lines.size(), 1u); // The one with other code.
	EXPECT_NE(g_lines[0].find("unknown"), std::string::npos);
	EXPECT_EQ(code.unknown[0], 0x55);
	EXPECT_EQ(code.probe[0], 0xff);

	// Registers, flags, vectors and the stack, on the way in and out.
	for (size_t i = 0; i < all_flags.size(); ++i) {
		const auto hooked = run(all_flags[i]);
		for (size_t side = 0; side < 2; ++side) {
			auto expected = plain[i][side], got = hooked[side];
			expected.flags &= Flags;
			got.flags &= Flags;
			EXPECT_EQ(std::memcmp(&expected, &got, sizeof(State)), 0) << "flags " << i << " side " << side;
		}
		EXPECT_EQ(hooked[0].flags & Flags, all_flags[i]);
	}

	// Functions that end with a jump to another one, and one that never returns.
	using Number        = uint32_t(KYTY_SYSV_ABI*)(uint32_t, uint32_t);
	const auto function = [](uint8_t* address) { return reinterpret_cast<Number>(address); };
	(void)Hooks::Report();
	EXPECT_EQ(function(code.tail_job)(41, 0), 42u);
	EXPECT_EQ(function(code.target)(41, 0), 41u);
	for (const uint32_t jumps: {0u, 1u, 2u, 9u}) {
		EXPECT_EQ(function(code.first)(jumps, 0), (jumps / 2 + 1) * 3 + (jumps + 1) / 2 * 5) << jumps;
	}
	for (int i = 0; i < 100; ++i) {
		EXPECT_EQ(function(code.call_gives_up)(0, 0), 42u);
	}
	const auto calls = [](const std::string& report, std::string_view name) {
		const auto at = report.find(" " + std::string(name) + "  ");
		return at == std::string::npos ? 0.0 : std::stod(report.substr(at + 1 + name.size()));
	};
	const auto jumped = Hooks::Report();
	EXPECT_EQ(calls(jumped, "tail job"), 101.0) << jumped;
	EXPECT_EQ(calls(jumped, "target"), 102.0) << jumped;
	EXPECT_EQ(calls(jumped, "first"), 1.0 + 1 + 2 + 5) << jumped;
	EXPECT_EQ(calls(jumped, "second"), 0.0 + 1 + 1 + 5) << jumped;

	// Many threads, deep and returning in their own order.
	std::vector<std::thread> threads;
	std::array<uint32_t, 8>  results {};
	for (auto& result: results) {
		threads.emplace_back([&] {
			for (int i = 0; i < 1000; ++i) EXPECT_EQ(function(code.tail_job)(i, 0), i + 1u);
			result = reinterpret_cast<uint32_t(KYTY_SYSV_ABI*)(uint32_t)>(code.fib)(20);
		});
	}
	for (auto& thread: threads) thread.join();
	for (const auto result: results) EXPECT_EQ(result, 6765u);

	// Mesh draws: two with the same shaders and meshes, one of them in a shadow map.
	alignas(8) static std::array<uint8_t, 0x2b00>    context {};
	alignas(8) static std::array<uint32_t, 1024>     buffer {};
	alignas(8) static std::array<uint64_t, 32>       mesh {}, geometry {}, pixel {};
	const auto set = [](uint64_t at, auto value) { std::memcpy(context.data() + at, &value, sizeof(value)); };
	const auto address = [](const auto& data, size_t index = 0) { return reinterpret_cast<uint64_t>(data.data() + index); };
	geometry[2] = 0x1000;
	pixel[2]    = 0x2000;
	set(Context::Bottom, address(buffer));
	set(Context::Top, address(buffer) + sizeof(buffer));
	set(Context::Cursor, address(buffer, 8));
	set(Context::Geometry, address(geometry));
	set(Context::Geometry + Context::StageRegisters, address(buffer, 512));
	set(Context::Geometry + Context::StageRegisterCount, 3u);
	set(Context::Geometry + Context::StageFirstRegister, 2u);
	set(Context::Geometry + Context::StageTable, address(buffer, 600));
	set(Context::Geometry + Context::StageTableDwords, 8u);
	set(Context::Pixel, address(pixel));
	set(Context::Constants, address(buffer, 700));
	set(Context::ConstantBytes, 64u);
	set(Context::Pass, 5u);
	buffer[514] = 7;
	std::array<uint32_t, 32> registers {}, none {};
	registers[2] = 7;
	registers[9] = 99; // Nobody set it here.

	using Draw = void(KYTY_SYSV_ABI*)(uint64_t, uint64_t, uint64_t, uint64_t);
	const auto draw = [&](uint8_t* function) {
		reinterpret_cast<Draw>(function)(0, address(context), 0, address(mesh));
		uint64_t end = 0;
		std::memcpy(&end, context.data() + Context::Cursor, sizeof(end));
		return end;
	};
	(void)Hooks::Report(); // Starts a new span.
	const auto first  = draw(code.draw);
	const auto second = draw(code.shadow_job);
	EXPECT_EQ(second, first + 24);

	const auto card = [&](uint64_t end, uint64_t pixel_shader, bool shadow) {
		Hooks::AtCard({.packet_end         = end,
		               .geometry           = {0x1000, 0},
		               .pixel              = pixel_shader,
		               .geometry_registers = registers,
		               .pixel_registers    = none,
		               .shadow             = shadow});
	};
	card(first + 4, 0x2000, false); // No mesh draw.
	EXPECT_EQ(Hooks::Checks().found, 0u);
	card(first, 0x2000, false);
	card(first, 0x2000, false); // It runs again, and counts once.
	auto checks = Hooks::Checks();
	EXPECT_EQ(checks.noted, 2u);
	EXPECT_EQ(checks.found, 1u);
	EXPECT_EQ(checks.shaders, 0u);
	EXPECT_EQ(checks.registers, 0u);
	EXPECT_EQ(checks.tables_read, 2u);
	EXPECT_EQ(checks.tables, 0u);
	registers[3] = 1;
	card(second, 0x2100, true);
	checks = Hooks::Checks();
	EXPECT_EQ(checks.shaders, 1u);
	EXPECT_EQ(checks.registers, 1u);
	EXPECT_EQ(checks.shadow[0][0], 1u);
	EXPECT_EQ(checks.shadow[1][1], 1u);

	const auto report = Hooks::Report();
	EXPECT_NE(report.find("[shadow map, 5 Depth-only] 1.0"), std::string::npos) << report;
	EXPECT_NE(report.find("shaders 1.0, render states 1.0, meshes 1.0, tables 1.0, constants 1.0"), std::string::npos)
	    << report;
	EXPECT_NE(report.find("2 of 2 noted draws found"), std::string::npos) << report;
	EXPECT_EQ(report.find("fib"), std::string::npos) << report; // Not called since the last one.
	std::fputs(report.c_str(), stderr);
}

TEST(GameDrawHooks, KnowWhatTheyMove) {
	for (const auto& site: Hooks::Sites2002()) {
		EXPECT_EQ(site.code.size() % 2, 0u) << site.name;
		EXPECT_GE(site.code.size() / 2, 14u) << site.name; // Room for the jump.
		EXPECT_TRUE(site.code.starts_with("554889e5")) << site.name;
	}
}

} // namespace

int main(int argc, char** argv) {
	::testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
