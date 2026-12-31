#include "common/abi.h"
#include "common/hostException.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "loader/guestInstructionPatcher.h"
#include "loader/storeSites.h"
#include "loader/x64InstructionEmulator.h"

#include <gtest/gtest.h>
#include <xbyak/xbyak.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace Sites    = Loader::StoreSites;
namespace Emulator = Loader::X64InstructionEmulator;
using Sites::Book;
using Sites::Mode;
using Sites::Place;
using Sites::State;
using Code     = Xbyak::CodeGenerator;
using Function = void(KYTY_SYSV_ABI*)();

constexpr uint64_t Mapping    = 0xb00000000;
constexpr uint64_t CodeSize   = 0x10000;
constexpr uint64_t StateStart = Mapping + CodeSize;
constexpr uint64_t StubStart  = Mapping + 0x20000;
constexpr uint64_t StubSize   = 0x20000;
constexpr uint64_t Data       = StubStart + StubSize;
constexpr uint64_t DataSize   = 0x2000;
constexpr uint64_t PageSize   = Libs::Graphics::TRACKER_PAGE_SIZE;
constexpr auto     Title      = "PPSA26344";
constexpr auto     Version    = "02.002.000";

struct Registers {
	uint64_t gpr[16];
	uint64_t flags;
	uint64_t red_zone[16];
	uint64_t entry_rsp; // Of the function.
	uint64_t unused[2]; // The next one is aligned.
	alignas(32) uint8_t ymm[16][32];
	bool operator==(const Registers& other) const { return std::memcmp(this, &other, sizeof(*this)) == 0; }
};
Registers* In() { return reinterpret_cast<Registers*>(StateStart); }
Registers* Out() { return In() + 1; }

std::atomic<uint32_t> g_faults {0};
std::atomic<uint32_t> g_writes {0};
std::atomic<bool>     g_refuse {false};
std::atomic<uint32_t> g_opened {0};
std::atomic<bool>     g_stays_closed {false}; // As a page with bytes of the card.
std::atomic<bool>     g_past {false};         // Write() goes past the protection and leaves it as it was.

// As the emulator's own: notes the store, opens the page and lets the instruction run again.
bool HandleFault(const Common::HostException::ExceptionInfo& info) {
	if (info.type != Common::HostException::ExceptionType::AccessViolation ||
	    info.access_violation_type != Common::HostException::AccessViolationType::Write ||
	    info.access_violation_vaddr < Data || info.access_violation_vaddr >= Data + DataSize) {
		return false;
	}
	Sites::FaultScope scope(info.native_context, info.exception_address, info.access_violation_vaddr);
	scope.Opens();
	g_faults++;
	return Common::VirtualMemory::Protect(Data, DataSize, Common::VirtualMemory::Mode::ExecuteReadWrite);
}

size_t Write(uint64_t vaddr, const void* data, uint64_t size) noexcept {
	if (g_refuse) {
		return 0;
	}
	g_writes++;
	using ProtectMode = Common::VirtualMemory::Mode;
	const bool past   = g_past;
	if (past && !Common::VirtualMemory::Protect(Data, DataSize, ProtectMode::ExecuteReadWrite)) {
		return 0;
	}
	std::memcpy(reinterpret_cast<void*>(vaddr), data, size);
	return !past || Common::VirtualMemory::Protect(Data, DataSize, ProtectMode::Read) ? size : 0;
}

// The same without the fault.
bool OpenPage(uint64_t, uint64_t vaddr) noexcept {
	if (g_stays_closed) {
		return false;
	}
	EXPECT_TRUE(vaddr >= Data && vaddr < Data + DataSize);
	g_opened++;
	return Common::VirtualMemory::Protect(Data, DataSize, Common::VirtualMemory::Mode::ExecuteReadWrite);
}

class StoreSiteTest: public testing::Test {
protected:
	void SetUp() override {
		Xbyak::ClearError();
		ASSERT_TRUE(Common::HostException::InstallHandler(HandleFault));
		ASSERT_TRUE(Common::VirtualMemory::AllocFixed(Mapping, Data + DataSize - Mapping,
		                                              Common::VirtualMemory::Mode::ExecuteReadWrite));
		m_folder = std::filesystem::temp_directory_path() /
		           ("kyty_store_sites_" +
		            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
		std::filesystem::create_directories(m_folder);
		m_regions.resize(Libs::Graphics::TRACKER_ADDRESS_SIZE / Libs::Graphics::TRACKER_REGION_SIZE);
		m_regions[Data / Libs::Graphics::TRACKER_REGION_SIZE] = m_pages.data();
		Sites::SetWatchers(m_regions.data());
		Sites::SetWriter(Write);
		g_faults = g_writes = g_opened = 0;
		g_refuse = g_stays_closed = g_past = false;
	}

	void TearDown() override {
		Sites::Close();
		Sites::SetWatchers(nullptr);
		Sites::SetOpener(nullptr);
		Loader::UnregisterGuestInstructionPatchModule(reinterpret_cast<void*>(Mapping));
		EXPECT_TRUE(Common::VirtualMemory::Free(Mapping, Data + DataSize - Mapping));
		std::error_code error;
		std::filesystem::remove_all(m_folder, error);
	}

	// Emits code anew, without patches, and registers it.
	void Load(const std::function<void(Code&)>& emit) {
		std::memset(reinterpret_cast<void*>(Mapping), 0xcc, CodeSize);
		Code code(CodeSize, reinterpret_cast<void*>(Mapping));
		emit(code);
		ASSERT_EQ(Xbyak::GetError(), 0);
		m_pristine.assign(reinterpret_cast<const uint8_t*>(Mapping),
		                  reinterpret_cast<const uint8_t*>(Mapping + CodeSize));
		Restore();
	}
	void Restore() {
		std::memcpy(reinterpret_cast<void*>(Mapping), m_pristine.data(), m_pristine.size());
		Common::VirtualMemory::FlushInstructionCache(Mapping, CodeSize);
		Loader::RegisterGuestInstructionPatchModule(reinterpret_cast<void*>(Mapping), CodeSize,
		                                            reinterpret_cast<void*>(StubStart), StubSize);
	}
	[[nodiscard]] bool IsPatched() const {
		return std::memcmp(reinterpret_cast<const void*>(Mapping), m_pristine.data(), m_pristine.size()) != 0;
	}

	void Open(Mode mode, uint32_t limit = 200, const std::filesystem::path& shipped = {}) {
		const std::array<std::pair<uint64_t, uint64_t>, 1> segments {{{Mapping, CodeSize}}};
		Sites::Open(mode, limit, m_folder,
		            {.title           = Title,
		             .version         = Version,
		             .base            = Mapping,
		             .code            = segments,
		             .function_starts = m_starts,
		             .read            = [this](uint64_t address, void* data, uint64_t size) {
			             std::memcpy(data, m_pristine.data() + (address - Mapping), size);
			             return true;
		             }},
		            shipped);
		Sites::Patch({}, m_written);
	}
	void Close() {
		Sites::Save();
		Sites::Close();
	}

	// The page of the data has watchers, so the stubs ask, and a plain store faults.
	void Watch(bool closed) {
		m_pages.fill(0);
		const auto page = Data / PageSize % Libs::Graphics::TRACKER_REGION_PAGES;
		m_pages[page * 2]     = 1;
		m_pages[page * 2 + 3] = 1; // The second one is closed to loads as well.
		if (closed) {
			ASSERT_TRUE(Common::VirtualMemory::Protect(Data, DataSize, Common::VirtualMemory::Mode::Read));
		}
	}

	[[nodiscard]] std::filesystem::path File() const { return m_folder / Sites::FileName(Title, Version); }
	void WriteText(const std::filesystem::path& file, const std::string& text) const {
		std::ofstream(file, std::ios::binary) << text;
	}
	[[nodiscard]] static std::string Text(const std::filesystem::path& file) {
		std::ifstream in(file, std::ios::binary);
		return {std::istreambuf_iterator<char>(in), {}};
	}
	[[nodiscard]] Book ReadBook() const {
		std::string why;
		auto        book = Book::Read(Text(File()), why);
		EXPECT_TRUE(book) << why;
		return book.value_or(Book {});
	}

	// One session that lets the function's stores fault.
	void Record(const std::function<void()>& run) {
		Open(Mode::Record);
		EXPECT_FALSE(IsPatched());
		Watch(true);
		run();
		Close();
	}

	std::filesystem::path       m_folder;
	std::vector<uint8_t>        m_pristine;
	std::vector<uintptr_t>      m_starts {Mapping};
	std::vector<std::pair<uint64_t, uint64_t>> m_written; // By patches of the user.
	std::vector<const uint8_t*> m_regions;
	std::array<uint8_t, Libs::Graphics::TRACKER_REGION_PAGES * Libs::Graphics::TRACKER_PAGE_STATE_SIZE> m_pages {};
};

// All registers and flags from In(), the store, and all of them to Out().
void Surround(Code& c, const std::function<void(Code&)>& store) {
	const std::array saved {c.rbx, c.rbp, c.r12, c.r13, c.r14, c.r15};
	c.mov(c.ptr[c.rip + static_cast<const void*>(&Out()->entry_rsp)], c.rsp);
	for (const auto& reg: saved) {
		c.push(reg);
	}
	for (int i = 0; i < 16; ++i) {
		c.vmovups(Xbyak::Ymm(i), c.ptr[c.rip + static_cast<const void*>(In()->ymm[i])]);
	}
	c.push(c.qword[c.rip + static_cast<const void*>(&In()->flags)]);
	c.popfq();
	for (int i = 0; i < 16; ++i) {
		c.mov(c.rax, c.ptr[c.rip + static_cast<const void*>(&In()->red_zone[i])]);
		c.mov(c.ptr[c.rsp - 8 * (i + 1)], c.rax);
	}
	for (int i = 0; i < 16; ++i) {
		if (i != 4) c.mov(Xbyak::Reg64(i), c.ptr[c.rip + static_cast<const void*>(&In()->gpr[i])]);
	}
	store(c);
	for (int i = 0; i < 16; ++i) {
		c.mov(c.ptr[c.rip + static_cast<const void*>(&Out()->gpr[i])], Xbyak::Reg64(i));
	}
	for (int i = 0; i < 16; ++i) {
		c.mov(c.rax, c.ptr[c.rsp - 8 * (i + 1)]);
		c.mov(c.ptr[c.rip + static_cast<const void*>(&Out()->red_zone[i])], c.rax);
	}
	c.pushfq();
	c.pop(c.qword[c.rip + static_cast<const void*>(&Out()->flags)]);
	c.cld();
	for (int i = 0; i < 16; ++i) {
		c.vmovups(c.ptr[c.rip + static_cast<const void*>(Out()->ymm[i])], Xbyak::Ymm(i));
	}
	c.vzeroupper();
	for (auto reg = saved.rbegin(); reg != saved.rend(); ++reg) {
		c.pop(*reg);
	}
	c.ret();
}

void FillInput() {
	auto& in = *In();
	for (size_t i = 0; i < 16; ++i) {
		in.gpr[i]      = 0x1112131415161718ull * (i + 1);
		in.red_zone[i] = 0xa1a2a3a4a5a6a7a8ull ^ i;
		for (size_t byte = 0; byte < 32; ++byte) {
			in.ymm[i][byte] = static_cast<uint8_t>(i * 32 + byte + 1);
		}
	}
	in.gpr[0]  = Data + 64; // RAX, RDI and R12 are addresses, RCX and RSI indices.
	in.gpr[7]  = Data + 64;
	in.gpr[12] = Data + 64;
	in.gpr[1]  = 16;
	in.gpr[6]  = 8;
	in.flags   = 0xe97; // CF, PF, AF, SF, DF and OF.
}

struct Result {
	Registers            registers;
	std::vector<uint8_t> data;
	bool                 operator==(const Result&) const = default;
};
// Windows itself writes to the red zone when an instruction faults.
Result WithoutRedZone(Result result) {
	std::memset(result.registers.red_zone, 0, sizeof(result.registers.red_zone));
	return result;
}
Result RunSurrounded() {
	std::memset(Out(), 0, sizeof(Registers));
	reinterpret_cast<Function>(Mapping)();
	// Callers stand at different depths, so RSP counts from the entry: six registers are pushed there.
	Out()->gpr[4] -= std::exchange(Out()->entry_rsp, 0);
	EXPECT_EQ(static_cast<int64_t>(Out()->gpr[4]), -6 * 8);
	Result result {*Out(), std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(Data),
	                                            reinterpret_cast<const uint8_t*>(Data + DataSize))};
	std::memset(reinterpret_cast<void*>(Data), 0xcd, DataSize);
	return result;
}

struct Form {
	const char*                name;
	std::function<void(Code&)> store;
};
const std::vector<Form>& Forms() {
	static const auto*             data = reinterpret_cast<const void*>(Data + 128);
	static const std::vector<Form> forms {
	    {"ah", [](Code& c) { c.mov(c.byte[c.rdi + 1], c.ah); }},
	    {"r9b", [](Code& c) { c.mov(c.byte[c.rdi + c.rsi * 2 + 3], c.r9b); }},
	    {"sil", [](Code& c) { c.mov(c.byte[c.rdi], c.sil); }},
	    {"dx", [](Code& c) { c.mov(c.word[c.rdi], c.dx); }},
	    {"ebx", [](Code& c) { c.mov(c.dword[c.rdi], c.ebx); }},
	    {"ecx, index", [](Code& c) { c.mov(c.dword[c.rdi + c.rsi * 4], c.ecx); }},
	    {"rax to itself", [](Code& c) { c.mov(c.qword[c.rax], c.rax); }},
	    {"rax and rcx", [](Code& c) { c.mov(c.qword[c.rax + c.rcx * 1 + 8], c.rdx); }},
	    {"r13", [](Code& c) { c.mov(c.qword[c.r12 - 8], c.r13); }},
	    {"far", [](Code& c) { c.mov(c.qword[c.r12 + 0x400], c.r15); }},
	    {"rip", [](Code& c) { c.mov(c.qword[c.rip + data], c.rbx); }},
	    {"byte immediate", [](Code& c) { c.mov(c.byte[c.rdi], 0x7f); }},
	    {"immediate", [](Code& c) { c.mov(c.dword[c.rdi + 4], 0x80000001u); }},
	    {"signed immediate", [](Code& c) { c.mov(c.qword[c.rdi], static_cast<uint64_t>(-5)); }},
	    {"rip immediate", [](Code& c) { c.mov(c.dword[c.rip + data], 0x12345678u); }},
	    {"movups", [](Code& c) { c.movups(c.ptr[c.rdi + 3], c.xmm1); }},
	    {"movaps", [](Code& c) { c.movaps(c.ptr[c.rdi], c.xmm9); }},
	    {"vmovss", [](Code& c) { c.vmovss(c.dword[c.rdi], c.xmm2); }},
	    {"vmovsd", [](Code& c) { c.vmovsd(c.qword[c.rdi], c.xmm3); }},
	    {"vmovlps", [](Code& c) { c.vmovlps(c.qword[c.rdi], c.xmm4); }},
	    {"vmovhps", [](Code& c) { c.vmovhps(c.qword[c.rdi + 8], c.xmm4); }},
	    {"vmovq", [](Code& c) { c.vmovq(c.qword[c.rdi], c.xmm5); }},
	    {"vmovdqu", [](Code& c) { c.vmovdqu(c.ptr[c.rdi + 1], c.xmm6); }},
	    {"vmovups ymm", [](Code& c) { c.vmovups(c.ptr[c.rdi + 5], c.ymm7); }},
	    {"vmovaps ymm", [](Code& c) { c.vmovaps(c.ptr[c.rdi + c.rsi * 4], c.ymm15); }},
	    {"vextractf128", [](Code& c) { c.vextractf128(c.ptr[c.rdi], c.ymm8, 1); }},
	    {"into the next page", [](Code& c) { c.vmovups(c.ptr[c.rdi + 0xfb0], c.ymm8); }},
	};
	return forms;
}

std::string PlaceText(uint32_t offset, const Place& place) {
	Book book {.title = Title, .version = Version, .places = {{offset, place}}, .merged = {}};
	return book.Text();
}

TEST_F(StoreSiteTest, AllFormsAreRecordedCheckedAndPatched) {
	for (const auto& form: Forms()) {
		SCOPED_TRACE(form.name);
		Load([&](Code& c) { Surround(c, form.store); });
		FillInput();
		std::memset(reinterpret_cast<void*>(Data), 0xcd, DataSize);
		m_pages.fill(0);
		const auto plain = RunSurrounded();

		Record([&] { EXPECT_EQ(WithoutRedZone(RunSurrounded()), WithoutRedZone(plain)); });
		auto book = ReadBook();
		ASSERT_EQ(book.places.size(), 1u);
		EXPECT_EQ(book.places.begin()->second.state, State::Seen) << book.places.begin()->second.reason;
		EXPECT_EQ(book.places.begin()->second.faults, 1u);
		EXPECT_EQ(book.places.begin()->second.opened, 1u);

		// Not checked yet, so nothing is patched.
		Open(Mode::On);
		EXPECT_FALSE(IsPatched());
		Close();

		Restore();
		Open(Mode::Check);
		EXPECT_TRUE(IsPatched());
		const auto faults = g_faults.load();
		for (uint64_t i = 1; i <= Sites::MinCompared; ++i) {
			Watch(true);
			EXPECT_EQ(WithoutRedZone(RunSurrounded()), WithoutRedZone(plain));
			EXPECT_EQ(g_faults, faults + i);
			if (i == Sites::MinCompared - 1) {
				Sites::Save();
				EXPECT_EQ(ReadBook().places.begin()->second.state, State::Seen);
			}
		}
		Close();
		book = ReadBook();
		EXPECT_EQ(book.places.begin()->second.state, State::Sure) << book.places.begin()->second.reason;
		EXPECT_EQ(book.places.begin()->second.compared, Sites::MinCompared);
		EXPECT_EQ(book.places.begin()->second.faults, 1 + Sites::MinCompared); // Also those of the copies in the stub.

		Restore();
		Open(Mode::On);
		EXPECT_TRUE(IsPatched());
		Watch(false);
		g_writes = 0;
		EXPECT_EQ(RunSurrounded(), plain);
		EXPECT_EQ(g_writes, 1u);
		g_refuse = true;
		EXPECT_EQ(RunSurrounded(), plain);
		g_refuse = false;
		m_pages.fill(0);
		EXPECT_EQ(RunSurrounded(), plain);
		Sites::SetWatchers(nullptr);
		EXPECT_EQ(RunSurrounded(), plain);
		Sites::SetWatchers(m_regions.data());
		EXPECT_EQ(g_writes, 1u);
		Close();
		EXPECT_EQ(ReadBook().places.begin()->second.stored, 1u);
		std::filesystem::remove(File());
	}
}

TEST_F(StoreSiteTest, OnlyPlainStoresAreDescribed) {
	using Emulator::StoreRefusal;
	const auto describe = [&](const std::function<void(Code&)>& emit) {
		Load(emit);
		Emulator::StoreForm form;
		return Emulator::DescribeStore(Mapping, form);
	};
	EXPECT_EQ(describe([](Code& c) { c.mov(c.ptr[c.rdi], c.rax); }), StoreRefusal::None);
	EXPECT_EQ(describe([](Code& c) { c.mov(c.ptr[c.rsp + 8], c.rax); }), StoreRefusal::Stack);
	EXPECT_EQ(describe([](Code& c) { c.mov(c.rax, c.ptr[c.rdi]); }), StoreRefusal::Kind);
	EXPECT_EQ(describe([](Code& c) { c.xchg(c.ptr[c.rdi], c.rax); }), StoreRefusal::Kind);
	EXPECT_EQ(describe([](Code& c) { c.lock(); c.add(c.ptr[c.rdi], c.rax); }), StoreRefusal::Kind);
	EXPECT_EQ(describe([](Code& c) { c.add(c.ptr[c.rdi], c.rax); }), StoreRefusal::Kind);
	EXPECT_EQ(describe([](Code& c) { c.rep(); c.stosq(); }), StoreRefusal::Kind);
	EXPECT_EQ(describe([](Code& c) { c.vmovntps(c.ptr[c.rdi], c.ymm0); }), StoreRefusal::Kind);
	EXPECT_EQ(describe([](Code& c) { c.vmaskmovps(c.ptr[c.rdi], c.ymm0, c.ymm1); }), StoreRefusal::Kind);
	EXPECT_EQ(describe([](Code& c) { for (const int byte: {0x64, 0x48, 0x89, 0x07}) c.db(byte); }), StoreRefusal::Address);
	EXPECT_EQ(describe([](Code& c) { for (const int byte: {0x67, 0x89, 0x07}) c.db(byte); }), StoreRefusal::Address);
	EXPECT_EQ(describe([](Code& c) { c.db(0x06); }), StoreRefusal::NotDecoded);
}

// Two bytes have to take others with them.
TEST_F(StoreSiteTest, NothingMovesThatACallOrAJumpNeeds) {
	const auto reason = [&](const std::function<void(Code&)>& emit) {
		Load(emit);
		Record([] { reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, uint32_t)>(Mapping)(Data + 64, 7); });
		Restore();
		Open(Mode::Check);
		EXPECT_FALSE(IsPatched());
		Close();
		const auto book = ReadBook();
		EXPECT_EQ(book.places.size(), 1u);
		std::filesystem::remove(File());
		return book.places.empty() ? std::string {} : book.places.begin()->second.reason;
	};
	// Its return address would lie in the stub, and an exception could not unwind through it.
	EXPECT_EQ(reason([](Code& c) {
		          Xbyak::Label other;
		          c.mov(c.dword[c.rdi], c.esi);
		          c.call(other);
		          c.ret();
		          c.L(other);
		          c.ret();
	          }),
	          "no room");
	EXPECT_EQ(reason([](Code& c) {
		          Xbyak::Label next;
		          c.mov(c.dword[c.rdi], c.esi);
		          c.L(next);
		          c.dec(c.esi);
		          c.jnz(next);
		          c.ret();
	          }),
	          "no room");
	// From another function.
	m_starts = {Mapping, Mapping + 0x100};
	EXPECT_EQ(reason([](Code& c) {
		          Xbyak::Label next;
		          c.mov(c.dword[c.rdi], c.esi);
		          c.L(next);
		          c.mov(c.dword[c.rdi + 8], c.esi);
		          c.ret();
		          while (c.getSize() < 0x100) c.nop();
		          c.jmp(next, Code::T_NEAR);
	          }),
	          "a jump goes there");
	// From a landing pad of its own, which only the unwinder knows.
	m_starts = {Mapping};
	EXPECT_EQ(reason([](Code& c) {
		          Xbyak::Label next;
		          c.mov(c.dword[c.rdi], c.esi);
		          c.L(next);
		          c.mov(c.dword[c.rdi + 8], c.esi);
		          c.ret();
		          c.nop();
		          c.jmp(next, Code::T_SHORT);
	          }),
	          "a jump goes there");
	// From a patch of the user: a jump, a short one, LEA, and the whole address, each to the second store.
	const auto store = [](Code& c) {
		c.mov(c.dword[c.rdi], c.esi);
		c.mov(c.dword[c.rdi + 8], c.esi);
		c.ret();
	};
	constexpr uint64_t Cave = StubStart + StubSize - 0x100, Second = Mapping + 2;
	const auto         cave = [&](const std::function<void(Code&)>& emit) {
		std::memset(reinterpret_cast<void*>(Cave), 0, 0x100);
		Code code(0x100, reinterpret_cast<void*>(Cave));
		emit(code);
		EXPECT_EQ(Xbyak::GetError(), 0);
		m_written = {{Cave, 0x100}};
	};
	cave([](Code& c) { c.jmp(reinterpret_cast<const void*>(Second), Code::T_NEAR); });
	EXPECT_EQ(reason(store), "a jump goes there");
	cave([](Code& c) {
		c.lea(c.rax, c.ptr[c.rip + reinterpret_cast<const void*>(Second)]);
		c.jmp(c.rax);
	});
	EXPECT_EQ(reason(store), "a jump goes there");
	cave([](Code& c) { c.dq(Second); });
	EXPECT_EQ(reason(store), "a jump goes there");
	m_written = {{Mapping + 0x20, 0x10}};
	EXPECT_EQ(reason([&](Code& c) {
		          store(c);
		          while (c.getSize() < 0x24) c.nop();
		          c.jmp(reinterpret_cast<const void*>(Second), Code::T_SHORT);
	          }),
	          "a jump goes there");
	// To the first one it may jump: the stub begins there.
	cave([](Code& c) { c.jmp(reinterpret_cast<const void*>(Mapping), Code::T_NEAR); });
	Load(store);
	Record([] { reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, uint32_t)>(Mapping)(Data + 64, 7); });
	Restore();
	Open(Mode::Check);
	EXPECT_TRUE(IsPatched());
}

TEST_F(StoreSiteTest, ADifferenceIsNotedAndThePlaceStaysUnpatched) {
	Load([](Code& c) {
		c.mov(c.dword[c.rdi + 4], 0x80000001u);
		c.ret();
	});
	const auto run = [] { reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t)>(Mapping)(Data); };
	Record(run);
	Restore();
	Open(Mode::Check);
	ASSERT_TRUE(IsPatched());
	// The copies in the stub now store something else.
	const uint32_t wanted = 0x80000001u, other = 0x80000002u;
	uint32_t       changed = 0;
	for (auto at = StubStart; at + sizeof(wanted) <= StubStart + 0x1000; ++at) {
		if (std::memcmp(reinterpret_cast<const void*>(at), &wanted, sizeof(wanted)) == 0) {
			std::memcpy(reinterpret_cast<void*>(at), &other, sizeof(other));
			changed++;
		}
	}
	EXPECT_EQ(changed, 2u);
	Common::VirtualMemory::FlushInstructionCache(StubStart, StubSize);
	Watch(true);
	run();
	Close();
	EXPECT_EQ(ReadBook().places.begin()->second.state, State::Failed);
	for (const auto mode: {Mode::Check, Mode::On}) {
		Restore();
		Open(mode);
		EXPECT_FALSE(IsPatched());
		Close();
		EXPECT_EQ(ReadBook().places.begin()->second.state, State::Failed);
	}
}

TEST_F(StoreSiteTest, TheFileThatComesWithTheEmulatorIsUsed) {
	Load([](Code& c) { Surround(c, Forms().front().store); });
	FillInput();
	Record([] { (void)RunSurrounded(); });
	Restore();
	Open(Mode::Check);
	for (uint64_t i = 0; i < Sites::MinCompared; ++i) {
		Watch(true);
		(void)RunSurrounded();
	}
	Close();
	const auto shipped = m_folder / "shipped";
	std::filesystem::create_directory(shipped);
	std::filesystem::rename(m_folder / Sites::FileName(Title, Version), shipped / "PPSA26344_02.002.000.shipped.stores");

	Restore();
	Open(Mode::On);
	EXPECT_FALSE(IsPatched());
	Close();
	Restore();
	Open(Mode::On, 200, shipped);
	EXPECT_TRUE(IsPatched());
	Close();
}

TEST_F(StoreSiteTest, OtherCodeAndTheLimitLeavePlacesOut) {
	const auto emit = [](Code& c) {
		c.mov(c.qword[c.rdi + 0x100], c.rsi);
		c.mov(c.qword[c.rdi + 0x200], c.rsi);
		c.ret();
	};
	const auto run = [] { reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, uint64_t)>(Mapping)(Data, 9); };
	Load(emit);
	Record(run);
	ASSERT_EQ(ReadBook().places.size(), 1u); // The first one opened the page.
	Load([&](Code& c) {
		emit(c);
		c.nop();
	});
	Open(Mode::Check);
	EXPECT_FALSE(IsPatched());
	Close();
	EXPECT_EQ(ReadBook().places.begin()->second.reason, "code changed");

	Load(emit);
	Open(Mode::Check, 0);
	EXPECT_FALSE(IsPatched());
	Close();
}

// A store with a stub, and maybe one behind it to the same page that has none.
class StoreSiteOpening: public StoreSiteTest {
protected:
	static constexpr uint32_t Rounds = 800;

	void Prepare(bool second) {
		Load([&](Code& c) {
			c.mov(c.qword[c.rdi + 0x100], c.rsi);
			if (second) {
				c.mov(c.ptr[c.rdi], c.esi); // Two bytes: too short for a jump, and the next one is needed.
			}
			c.ret();
		});
		Record([&] { Run(1); });
		Restore();
		Open(Mode::Check);
		for (uint64_t i = 0; i < Sites::MinCompared; ++i) {
			Watch(true);
			Run(1);
		}
		Close();
		Restore();
		Sites::SetOpener(OpenPage);
		Open(Mode::On);
		ASSERT_TRUE(IsPatched());
		g_faults = g_writes = g_opened = 0;
	}
	// Uploads close the page between two rounds.
	void Rounded(bool second) {
		for (uint64_t i = 1; i <= Rounds; ++i) {
			Watch(true);
			Run(i);
			ASSERT_EQ(*reinterpret_cast<const volatile uint64_t*>(Data + 0x100), i);
			ASSERT_EQ(*reinterpret_cast<const volatile uint32_t*>(Data), second ? i : 0u);
		}
	}
	static void Run(uint64_t value) { reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, uint64_t)>(Mapping)(Data, value); }
};

TEST_F(StoreSiteOpening, APageStoredToAgainIsOpened) {
	ASSERT_NO_FATAL_FAILURE(Prepare(true));
	std::memset(reinterpret_cast<void*>(Data), 0, DataSize);
	g_past = true;
	ASSERT_NO_FATAL_FAILURE(Rounded(true));
	// One in eight stays closed to find out, and only then the second store faults.
	EXPECT_EQ(g_opened, Rounds / 8 * 7);
	EXPECT_EQ(g_faults, Rounds / 8);
	EXPECT_EQ(g_writes, Rounds / 8);
}

TEST_F(StoreSiteOpening, APageStoredToOnceStaysClosed) {
	ASSERT_NO_FATAL_FAILURE(Prepare(false));
	std::memset(reinterpret_cast<void*>(Data), 0, DataSize);
	g_past = true;
	ASSERT_NO_FATAL_FAILURE(Rounded(false));
	EXPECT_EQ(g_faults, 0u);
	EXPECT_LT(g_opened, 64u); // Until it is known.
	EXPECT_EQ(g_opened + g_writes, Rounds);
}

TEST_F(StoreSiteOpening, APageThatHasToStayClosedIsStoredPast) {
	ASSERT_NO_FATAL_FAILURE(Prepare(false));
	std::memset(reinterpret_cast<void*>(Data), 0, DataSize);
	g_stays_closed = g_past = true;
	ASSERT_NO_FATAL_FAILURE(Rounded(false));
	EXPECT_EQ(g_opened, 0u);
	EXPECT_EQ(g_faults, 0u);
	EXPECT_EQ(g_writes, Rounds);
}

// All registers and flags are as after the plain store, also if the page is opened.
TEST_F(StoreSiteTest, OpeningThePageKeepsAllRegisters) {
	Load([](Code& c) { Surround(c, [](Code& store) { store.vmovups(store.ptr[store.rdi + 5], store.ymm7); }); });
	FillInput();
	std::memset(reinterpret_cast<void*>(Data), 0xcd, DataSize);
	m_pages.fill(0);
	const auto plain = RunSurrounded();
	Record([] { (void)RunSurrounded(); });
	Restore();
	Sites::SetOpener(OpenPage);
	Open(Mode::Check);
	const auto faults = g_faults.load();
	// Of four rounds three fault and are compared, and one opens the page.
	for (uint64_t i = 0; i < Sites::MinCompared / 3 * 4 + 4; ++i) {
		Watch(true);
		EXPECT_EQ(WithoutRedZone(RunSurrounded()), WithoutRedZone(plain));
	}
	EXPECT_EQ(g_opened, Sites::MinCompared / 3 + 1);
	EXPECT_EQ(g_faults - faults, Sites::MinCompared / 3 * 3 + 3);
	Close();
	EXPECT_EQ(ReadBook().places.begin()->second.state, State::Sure);
	Restore();
	Open(Mode::On);
	g_opened = 0;
	g_past   = true; // The first round leaves the page closed.
	for (int i = 0; i < 4; ++i) {
		Watch(true);
		EXPECT_EQ(WithoutRedZone(RunSurrounded()), WithoutRedZone(plain));
	}
	EXPECT_EQ(g_opened, 3u);
}

TEST_F(StoreSiteTest, ThreadsShareAStub) {
	Load([](Code& c) {
		c.mov(c.qword[c.rdi + 0x100], c.rsi);
		c.ret();
	});
	const auto store = reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, uint64_t)>(Mapping);
	Record([&] { store(Data, 1); });
	Restore();
	Open(Mode::Check);
	for (uint64_t i = 0; i < Sites::MinCompared; ++i) {
		Watch(true);
		store(Data, 1);
	}
	Close();
	Restore();
	Open(Mode::On);
	ASSERT_TRUE(IsPatched());
	Watch(false);
	g_writes = 0;
	constexpr uint64_t    Rounds = 20000;
	std::atomic<uint32_t> wrong {0};
	const auto            work = [&](uint64_t to) {
		for (uint64_t i = 1; i <= Rounds; ++i) {
			store(to, i * to);
			if (*reinterpret_cast<const volatile uint64_t*>(to + 0x100) != i * to) wrong++;
		}
	};
	std::thread other(work, Data + 8);
	work(Data);
	other.join();
	EXPECT_EQ(wrong, 0u);
	EXPECT_EQ(g_writes, 2 * Rounds);
}

// Zeros in all registers but the address would hide a stub that takes the wrong one.
TEST_F(StoreSiteTest, ZerosDoNotCountAsCompared) {
	Load([](Code& c) { Surround(c, [](Code& store) { store.mov(store.qword[store.rdi + 0x100], store.rax); }); });
	std::memset(In(), 0, sizeof(Registers));
	In()->gpr[7] = Data;
	In()->flags  = 0x202;
	Record([] { (void)RunSurrounded(); });
	Restore();
	Open(Mode::Check);
	Watch(true);
	(void)RunSurrounded();
	In()->gpr[3] = 1;
	Watch(true);
	(void)RunSurrounded();
	Close();
	EXPECT_EQ(ReadBook().places.begin()->second.compared, 1u);
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
// Threads and fibers of the game have small stacks. Where a fault fits, the stub has to fit as well.
TEST_F(StoreSiteTest, TheStubNeedsLessStackThanAFault) {
	constexpr uint64_t Switch = StateStart + 0x8000, Stack = StateStart + 0x9000, StackSize = 0x7000;
	Code               c(0x100, reinterpret_cast<void*>(Switch));
	// As RunOnGuestStack: with no limits in the thread's block, or the probes of large frames walk away from the
	// host's stack.
	const auto limit = [&](size_t offset) {
		c.putSeg(c.gs);
		return c.qword[Xbyak::RegExp(offset)]; // The plain number would be an address of 64 bits.
	};
	c.push(c.rbp);
	c.push(c.r14);
	c.push(c.r15);
	c.mov(c.rbp, c.rsp);
	c.mov(c.r14, limit(0x08));
	c.mov(c.r15, limit(0x10));
	c.xor_(c.eax, c.eax);
	c.mov(limit(0x08), c.rax);
	c.mov(limit(0x10), c.rax);
	c.mov(c.rsp, Stack + StackSize);
	c.mov(c.rax, Mapping);
	c.call(c.rax);
	c.mov(c.rsp, c.rbp);
	c.mov(limit(0x08), c.r14);
	c.mov(limit(0x10), c.r15);
	c.pop(c.r15);
	c.pop(c.r14);
	c.pop(c.rbp);
	c.ret();
	ASSERT_EQ(Xbyak::GetError(), 0);
	const auto used = [&] {
		std::memset(reinterpret_cast<void*>(Stack), 0xa5, StackSize);
		reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, uint64_t)>(Switch)(Data, 9);
		uint64_t untouched = 0;
		while (untouched < StackSize && reinterpret_cast<const uint8_t*>(Stack)[untouched] == 0xa5) ++untouched;
		return StackSize - untouched;
	};
	Load([](Code& code) {
		code.mov(code.qword[code.rdi + 0x100], code.rsi);
		code.ret();
	});
	uint64_t fault = 0;
	Record([&] { fault = used(); });
	Restore();
	Open(Mode::Check);
	for (uint64_t i = 0; i < Sites::MinCompared; ++i) {
		Watch(true);
		(void)used();
	}
	Close();
	Restore();
	Open(Mode::On);
	ASSERT_TRUE(IsPatched());
	Watch(false);
	g_writes       = 0;
	const auto stub = used();
	EXPECT_EQ(g_writes, 1u);
	std::printf("stack of a fault: %llu bytes, of a stub: %llu, without the emulator's own work\n",
	            static_cast<unsigned long long>(fault), static_cast<unsigned long long>(stub));
	EXPECT_LT(stub, fault);
}
#endif

TEST_F(StoreSiteTest, AFileOfAnotherGameIsKeptAndNotUsed) {
	Load([](Code& c) {
		c.mov(c.qword[c.rdi + 0x100], c.rsi);
		c.ret();
	});
	const auto run = [] { reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, uint64_t)>(Mapping)(Data, 9); };
	Record(run);
	auto book = ReadBook();
	book.places.begin()->second.state    = State::Sure;
	book.places.begin()->second.compared = Sites::MinCompared - 1;
	WriteText(File(), book.Text());
	Open(Mode::On);
	EXPECT_FALSE(IsPatched());
	Close();
	book.places.begin()->second.compared = Sites::MinCompared;
	const auto good                      = book.Text();
	const auto changed                = [&](std::string_view from, std::string_view to) {
		auto text = good;
		return text.replace(text.find(from), from.size(), to);
	};
	WriteText(File(), good);
	Open(Mode::On);
	EXPECT_TRUE(IsPatched());
	Close();
	for (const auto& text: {changed("PPSA26344", "PPSA00001"), changed("02.002.000", "01.512.000"),
	                        changed("store-sites 1", "store-sites 2"), good.substr(0, good.size() - 3),
	                        std::string("nonsense"), std::string(100000, 'a'), std::string {}}) {
		Restore();
		WriteText(File(), text);
		Record(run); // Starts a file of its own, and the other one stays beside it.
		EXPECT_EQ(ReadBook().places.begin()->second.state, State::Seen);
		auto old = File();
		old += ".old";
		EXPECT_EQ(Text(old), text);
		WriteText(File(), text);
		Open(Mode::On);
		EXPECT_FALSE(IsPatched());
		Close();
	}
}

TEST_F(StoreSiteTest, OffsetsOfAFileCannotCauseAPatch) {
	Load([](Code& c) {
		c.mov(c.rax, 0x9090909007894890ull); // Has a store in its bytes.
		c.mov(c.qword[c.rdi + 0x100], c.rsi);
		c.ret();
	});
	// Its hash is right, but the function never gets there.
	Record([] { reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, uint64_t)>(Mapping + 3)(Data, 9); });
	auto inside = ReadBook();
	ASSERT_TRUE(inside.places.contains(3));
	inside.places.at(3).state = State::Sure;
	WriteText(File(), inside.Text());
	Open(Mode::Check);
	EXPECT_FALSE(IsPatched());
	Close();
	std::filesystem::remove(File());

	Record([] { reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, uint64_t)>(Mapping)(Data, 9); });
	auto place  = ReadBook().places.begin()->second;
	place.state = State::Sure;
	for (const uint32_t offset: {0u, 1u, 2u, 3u, 4u, 12u, static_cast<uint32_t>(CodeSize) - 1,
	                             static_cast<uint32_t>(CodeSize), 0x7fffffffu, 0xffffffffu}) {
		SCOPED_TRACE(offset);
		Restore();
		WriteText(File(), PlaceText(offset, place));
		Open(Mode::Check);
		EXPECT_FALSE(IsPatched());
		Close();
	}
}

TEST_F(StoreSiteTest, FilesOfOtherPlayersAddUpOnce) {
	Load([](Code& c) {
		c.mov(c.qword[c.rdi + 0x100], c.rsi);
		c.ret();
	});
	Record([] { reinterpret_cast<void(KYTY_SYSV_ABI*)(uint64_t, uint64_t)>(Mapping)(Data, 9); });
	auto  theirs = ReadBook();
	auto& place  = theirs.places.at(0);
	place.state  = State::Sure;
	place.faults = 100;
	place.compared = Sites::MinCompared;
	auto stray   = place;
	stray.hash ^= 1;
	theirs.places[0x40] = stray;
	WriteText(m_folder / "PPSA26344_02.002.000-friend.stores", theirs.Text());
	for (int i = 0; i < 2; ++i) {
		Restore();
		Open(Mode::On);
		EXPECT_TRUE(IsPatched());
		Close();
		const auto book = ReadBook();
		EXPECT_EQ(book.places.size(), 1u);
		EXPECT_EQ(book.places.at(0).faults, 101u);
		EXPECT_EQ(book.places.at(0).state, State::Sure);
	}
	place.state  = State::Failed;
	place.reason = "differs";
	WriteText(m_folder / "PPSA26344_02.002.000-other.stores", theirs.Text());
	Restore();
	Open(Mode::On);
	EXPECT_FALSE(IsPatched());
	Close();
	EXPECT_EQ(ReadBook().places.at(0).state, State::Failed);
}

TEST(StoreSiteBook, KeepsAllAndRefusesNonsense) {
	Place place {.length = 7, .kind = "mov", .hash = 0xfedcba9876543210ull, .faults = 5, .frame = 4, .opened = 3,
	             .stored = 2, .compared = 1, .state = State::Refused, .reason = "no room"};
	const auto  text = PlaceText(0x1234, place);
	std::string why;
	const auto  book = Book::Read(text, why);
	ASSERT_TRUE(book) << why;
	EXPECT_EQ(book->Text(), text);
	// Cut off anywhere.
	for (size_t size = 0; size < text.size(); ++size) {
		EXPECT_FALSE(Book::Read(std::string_view(text).substr(0, size), why)) << size;
	}
	const auto refused = [&](std::string_view from, std::string_view to) {
		auto other = text;
		other.replace(other.find(from), from.size(), to);
		return !Book::Read(other, why);
	};
	EXPECT_TRUE(refused("1234 7", "1234 16"));
	EXPECT_TRUE(refused("1234 7", "123456789 7"));
	EXPECT_TRUE(refused("1234 7", "-1 7"));
	EXPECT_TRUE(refused("1234 7", "1234 7 7"));
	EXPECT_TRUE(refused(" 5 4", " 99999999999999999999999 4"));
	EXPECT_TRUE(refused("no room", "../../etc"));
	EXPECT_TRUE(refused("refused", "perhaps"));
	EXPECT_TRUE(refused("end 1", "end 2"));
	EXPECT_TRUE(refused("title PPSA26344", "title ../../a.b"));
	EXPECT_FALSE(Book::Read(text + text, why));
	EXPECT_EQ(Sites::FileName("PPSA26344", "01.512.000"), "PPSA26344_01.512.000.stores");
	EXPECT_EQ(Sites::FileName("../PPSA26", "01.512.000"), "");
	EXPECT_EQ(Sites::FileName("PPSA26344", "../1"), "");
}

TEST(StoreSiteBook, AddsUp) {
	const Place seen {.length = 7, .kind = "mov", .hash = 1, .faults = 5};
	auto        sure = seen, failed = seen, changed = seen;
	sure.state   = State::Sure;
	failed.state = State::Failed;
	changed.hash = 2;
	sure.faults  = UINT64_MAX;
	Book ours {.title = "", .version = "", .places = {{1, seen}, {2, sure}, {3, failed}, {4, seen}}, .merged = {}};
	ours.Add({.title = "", .version = "", .places = {{1, sure}, {2, failed}, {3, sure}, {4, changed}, {5, sure}}, .merged = {}});
	EXPECT_EQ(ours.places.at(1).state, State::Sure);
	EXPECT_EQ(ours.places.at(1).faults, UINT64_MAX);
	EXPECT_EQ(ours.places.at(2).state, State::Failed);
	EXPECT_EQ(ours.places.at(3).state, State::Failed);
	EXPECT_EQ(ours.places.at(4).state, State::Seen);
	EXPECT_EQ(ours.places.at(4).faults, 5u);
	EXPECT_EQ(ours.places.at(5).state, State::Sure);
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
