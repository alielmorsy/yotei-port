#include "loader/cheats.h"

#include "common/logging/log.h"
#include "common/virtualMemory.h"
#include "kernel/memory.h"
#include "loader/runtimeLinker.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS && (defined(__x86_64__) || defined(_M_X64))
#define KYTY_CHEATS 1
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#define KYTY_CHEATS 0
#endif

#if KYTY_CHEATS
// Read by the code that the game runs, so they have plain names.
extern "C" {
[[gnu::used]] std::atomic<uint8_t> g_cheat_health {0};
[[gnu::used]] std::atomic<uint8_t> g_cheat_stance {0};
[[gnu::used]] std::atomic<uint8_t> g_cheat_ammo {0};
[[gnu::used]] std::atomic<uint8_t> g_cheat_purchases {0};
// Where in the game the player and the play mode are.
[[gnu::used]] uint64_t g_cheat_hero_slot = 0;
[[gnu::used]] uint64_t g_cheat_mode_slot = 0;
// Where the code goes on in the game.
[[gnu::used]] uint64_t g_cheat_back_health      = 0;
[[gnu::used]] uint64_t g_cheat_back_stance_cost = 0;
[[gnu::used]] uint64_t g_cheat_stance_store     = 0;
[[gnu::used]] uint64_t g_cheat_back_purchase    = 0;
[[gnu::used]] uint64_t g_cheat_back_coin        = 0;
[[gnu::used]] uint64_t g_cheat_back_ammo        = 0;
// Low halves of the return addresses of the removals that are not a weapon being used.
[[gnu::used]] uint32_t g_cheat_ret_purchase = 0;
[[gnu::used]] uint32_t g_cheat_ret_quest_a  = 0;
[[gnu::used]] uint32_t g_cheat_ret_quest_b  = 0;
[[gnu::used]] uint32_t g_cheat_ret_charge   = 0;
}

// The hooks. Each does what it took from the game, or not quite, and jumps back. None uses the stack.
// rax and the flags are free where they are changed.

// rdi = character, xmm0 = new health, xmm1 = old health. The player's only goes down when the game
// trims it to a new, lower maximum.
[[gnu::naked, gnu::used]] static void CheatHealth() {
	asm volatile("cmpb $0, g_cheat_health(%rip)\n\t"
	             "je 1f\n\t"
	             "movq g_cheat_hero_slot(%rip), %rax\n\t"
	             "cmpq (%rax), %rdi\n\t"
	             "jne 1f\n\t"
	             "vucomiss 0x1814(%rdi), %xmm0\n\t"
	             "jae 1f\n\t"
	             "vmaxss %xmm1, %xmm0, %xmm0\n\t"
	             "1:\n\t"
	             "vmovss %xmm0, 0x1818(%rdi)\n\t"
	             "jmpq *g_cheat_back_health(%rip)\n\t");
}

// The charges that using a stance costs.
[[gnu::naked, gnu::used]] static void CheatStanceCost() {
	asm volatile("cmpb $0, g_cheat_stance(%rip)\n\t"
	             "jne 1f\n\t"
	             "subl %edx, %r15d\n\t"
	             "1:\n\t"
	             "movq %rbx, %rdi\n\t"
	             "jmpq *g_cheat_back_stance_cost(%rip)\n\t");
}

// The jump that stores the lower number of charges after a hit.
[[gnu::naked, gnu::used]] static void CheatStanceHit() {
	asm volatile("cmpb $0, g_cheat_stance(%rip)\n\t"
	             "jne 1f\n\t"
	             "jmpq *g_cheat_stance_store(%rip)\n\t"
	             "1:\n\t"
	             "retq\n\t");
}

// The amount a transaction takes: edx = -cost, or nothing.
[[gnu::naked, gnu::used]] static void CheatPurchase() {
	asm volatile("cmpb $0, g_cheat_purchases(%rip)\n\t"
	             "jne 1f\n\t"
	             "negl %edx\n\t"
	             "jmp 2f\n\t"
	             "1:\n\t"
	             "xorl %edx, %edx\n\t"
	             "2:\n\t"
	             "movabsq $0x0968fb36c4954616, %rcx\n\t"
	             "jmpq *g_cheat_back_purchase(%rip)\n\t");
}

// Scripts add and remove items here, bets too: eax = item, edx = amount. Coin (38) is not taken.
[[gnu::naked, gnu::used]] static void CheatCoin() {
	asm volatile("movl (%rsi), %eax\n\t"
	             "movl 4(%rsi), %edx\n\t"
	             "cmpb $0, g_cheat_purchases(%rip)\n\t"
	             "je 1f\n\t"
	             "cmpl $38, %eax\n\t"
	             "jne 1f\n\t"
	             "testl %edx, %edx\n\t"
	             "jns 1f\n\t"
	             "xorl %edx, %edx\n\t"
	             "1:\n\t"
	             "jmpq *g_cheat_back_coin(%rip)\n\t");
}

// The game's add or spend function: rdi = owner, esi = item, edx = amount. The player's ammunition
// (items 0-4, 6, 10-15, 17, 19-21, 23-26) is not used up. Purchases, quest actions and the stored
// one-off charge take it as always.
[[gnu::naked, gnu::used]] static void CheatAmmo() {
	asm volatile("cmpb $0, g_cheat_ammo(%rip)\n\t"
	             "je 1f\n\t"
	             "movq g_cheat_hero_slot(%rip), %rax\n\t"
	             "cmpq (%rax), %rdi\n\t"
	             "jne 1f\n\t"
	             "testl %edx, %edx\n\t"
	             "jns 1f\n\t"
	             "movl 8(%rbp), %eax\n\t"
	             "cmpl g_cheat_ret_purchase(%rip), %eax\n\t"
	             "je 1f\n\t"
	             "cmpl g_cheat_ret_quest_a(%rip), %eax\n\t"
	             "je 1f\n\t"
	             "cmpl g_cheat_ret_quest_b(%rip), %eax\n\t"
	             "je 1f\n\t"
	             "cmpl g_cheat_ret_charge(%rip), %eax\n\t"
	             "je 1f\n\t"
	             "cmpl $26, %esi\n\t"
	             "ja 1f\n\t"
	             "movl $0x07bafc5f, %eax\n\t"
	             "btl %esi, %eax\n\t"
	             "jnc 1f\n\t"
	             "xorl %edx, %edx\n\t"
	             "1:\n\t"
	             "movq g_cheat_mode_slot(%rip), %rax\n\t"
	             "movzbl (%rax), %eax\n\t"
	             "jmpq *g_cheat_back_ammo(%rip)\n\t");
}
#endif

namespace Loader::Cheats {

namespace {

std::vector<std::pair<uint64_t, uint64_t>> g_written;
std::atomic<bool>                          g_installed {false};
std::atomic<uint8_t>                       g_resolve {0};
std::atomic<uint8_t>                       g_concentration {0};
std::atomic<bool>                          g_add_wanted {false};
std::atomic<AddResult>                     g_add_result {AddResult::None};
std::atomic<uint32_t>                      g_add_count {0};

#if KYTY_CHEATS
uint64_t g_base = 0; // Of the game in memory.

// In the game, from its base.
constexpr uint64_t HeroSlot    = 0x53C4308; // Pointer to the player.
constexpr uint64_t HeroVtable  = 0x1CDC658;
constexpr uint64_t ModeByte    = 0x50924D8;
constexpr uint64_t SlotTable   = 0x1AF7BF0; // Where each play mode has its inventory.
constexpr uint64_t Inventory   = 0x4FF61D0;
constexpr uint64_t NumberType  = 0x0F66010; // A function of the scripts' number type.

struct Hook {
	uint64_t             at;       // From the base of the game.
	std::vector<uint8_t> expected; // What has to be there.
	size_t               taken;    // Whole instructions that the jump takes over.
	void                 (*code)();
};

const std::array<Hook, 6>& Hooks() {
	static const std::array<Hook, 6> hooks {{
	    {0x14B2B0A,
	     {0xC5, 0xFA, 0x11, 0x87, 0x18, 0x18, 0x00, 0x00, 0x4C, 0x89, 0xF7, 0xC7, 0x45, 0xC8, 0x00,
	      0x00, 0x00, 0x00},
	     8,
	     CheatHealth},
	    {0x0CA8F9E,
	     {0x41, 0x29, 0xD7, 0x48, 0x89, 0xDF, 0x31, 0xD2, 0x31, 0xC9, 0x44, 0x89, 0xFE},
	     6,
	     CheatStanceCost},
	    {0x0CA790C, {0xE9, 0x8F, 0x01, 0x00, 0x00}, 5, CheatStanceHit},
	    {0x0E57510,
	     {0xF7, 0xDA, 0x48, 0xB9, 0x16, 0x46, 0x95, 0xC4, 0x36, 0xFB, 0x68, 0x09},
	     12,
	     CheatPurchase},
	    {0x061C136,
	     {0x8B, 0x06, 0x8B, 0x56, 0x04, 0x48, 0x8B, 0x4E, 0x08, 0x44, 0x0F, 0xB6, 0x46, 0x10},
	     5,
	     CheatCoin},
	    {0x0E31271,
	     {0x0F, 0xB6, 0x05, 0x60, 0x12, 0x26, 0x04, 0x41, 0x89, 0xF4, 0xFE, 0xC8, 0x3C, 0x02},
	     7,
	     CheatAmmo},
	}};
	return hooks;
}

// Safe for any address: the game moves and frees its memory while this looks at it.
bool ReadMemory(uint64_t at, void* data, size_t size) noexcept {
	SIZE_T done = 0;
	return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(at), data, size,
	                         &done) != 0 &&
	       done == size;
}

template <typename T>
T Read(uint64_t at) noexcept {
	T value {};
	return ReadMemory(at, &value, sizeof(value)) ? value : T {};
}

template <typename T>
void Write(uint64_t at, T value) noexcept {
	SIZE_T done = 0;
	(void)WriteProcessMemory(GetCurrentProcess(), reinterpret_cast<void*>(at), &value,
	                         sizeof(value), &done);
}

// Null while no save is loaded.
uint64_t Hero() noexcept {
	const auto hero = Read<uint64_t>(g_base + HeroSlot);
	return hero != 0 && Read<uint64_t>(hero) == g_base + HeroVtable ? hero : 0;
}

constexpr uint64_t HeapBegin = 0x1000000000;
constexpr uint64_t HeapEnd   = 0x2000000000;

// The concentration meter is a number from 0 to 1 in the data of the game's scripts, between the
// addresses of the player and of what it belongs to.
bool IsConcentration(uint64_t at, uint64_t hero) noexcept {
	float value = -1.0f;
	if (!ReadMemory(at, &value, sizeof(value)) || !(value >= 0.0f && value <= 1.0f) ||
	    Read<uint64_t>(at - 0x18) != hero) {
		return false;
	}
	const auto owner = Read<uint64_t>(at - 0x28);
	const auto type  = Read<uint64_t>(at + 8);
	return owner >= HeapBegin && owner < HeapEnd && Read<uint64_t>(at + 0x18) == owner &&
	       Read<uint64_t>(type) == 8 && Read<uint64_t>(type + 0x28) == g_base + NumberType;
}

std::vector<uint64_t> FindConcentration(uint64_t hero) {
	constexpr uint64_t    ChunkSize = 1u << 20u;
	std::vector<uint64_t> found;
	std::vector<uint64_t> chunk(ChunkSize / sizeof(uint64_t));

	MEMORY_BASIC_INFORMATION region {};
	for (uint64_t at = HeapBegin;
	     at < HeapEnd &&
	     VirtualQuery(reinterpret_cast<const void*>(at), &region, sizeof(region)) != 0;) {
		const auto end = reinterpret_cast<uint64_t>(region.BaseAddress) + region.RegionSize;
		const auto protect = region.Protect & 0xffu;
		const bool writable =
		    region.State == MEM_COMMIT && (region.Protect & PAGE_GUARD) == 0 &&
		    (protect == PAGE_READWRITE || protect == PAGE_WRITECOPY ||
		     protect == PAGE_EXECUTE_READWRITE || protect == PAGE_EXECUTE_WRITECOPY);
		for (; writable && at < end; at += ChunkSize) {
			const auto size = std::min(ChunkSize, end - at);
			if (!ReadMemory(at, chunk.data(), size)) {
				continue;
			}
			for (size_t i = 0; i < size / sizeof(uint64_t); i++) {
				const auto meter = at + i * sizeof(uint64_t) + 0x18;
				if (chunk[i] == hero && IsConcentration(meter, hero)) {
					found.push_back(meter);
				}
			}
		}
		at = end;
	}
	return found;
}

// Raises every resource below 999 to 999, or to the game's limit, and records it as the game does
// when an item is gained. Ammunition is not touched.
AddResult AddResources() noexcept {
	constexpr int32_t Target = 999;
	constexpr std::array<uint32_t, 15> Items {27, 28, 29, 30, 31, 32, 33, 34,
	                                          35, 36, 38, 39, 40, 41, 42};
	const auto codex_entry = [](uint32_t item) -> int {
		switch (item) {
			case 27: return 9;
			case 28: return 13;
			case 29: return 23;
			case 32: return 24;
			case 33: return 27;
			case 34: return 28;
			case 35: return 20;
			case 36: return 0;
			case 39: return 16;
			case 40: return 17;
			case 41: return 18;
			case 42: return 19;
			default: return -1;
		}
	};

	const auto hero = Hero();
	if (hero == 0) {
		return AddResult::NotInGame;
	}
	const auto     mode      = Read<uint8_t>(g_base + ModeByte);
	const uint64_t slot      = mode >= 1 && mode <= 3
	                               ? Read<uint64_t>(g_base + SlotTable + (mode - 1u) * 8u)
	                               : 0xA18;
	const uint64_t book      = mode == 3 ? 0x2298 : mode == 1 ? 0x27E0 : 0xC90;
	const auto     inventory = g_base + Inventory;

	bool added = false;
	for (const auto item: Items) {
		const auto address = inventory + slot + 0x50 + item * 4u;
		int32_t    have    = 0;
		const auto limit   = Read<int32_t>(hero + 0x3040 + item * 4u);
		const auto want    = std::min(Target, limit);
		if (!ReadMemory(address, &have, sizeof(have)) || have >= want) {
			continue;
		}
		Write<int32_t>(address, want);
		const auto entry = inventory + book + 0x50 + item * 8u; // +0 "new" mark, +4 obtained
		const auto mark  = Read<uint32_t>(entry);
		if (mark % 2u == 0) {
			Write<uint32_t>(entry, mark - mark % 4u + 1u);
			Write<uint8_t>(entry + 4, 1);
		}
		if (const auto codex = codex_entry(item); codex >= 0) {
			Write<uint8_t>(inventory + book + 0x1D0 + static_cast<uint64_t>(codex), 1);
		}
		added = true;
	}

	// The counters the game raises when the inventory has changed.
	const auto mask = static_cast<uint8_t>(Read<uint8_t>(inventory + 0x30 + slot) |
	                                       Read<uint8_t>(inventory + 0x30 + book));
	if (added && mask != 0 && Read<uint8_t>(inventory + 0x9C2D8) != 0) {
		Write<uint32_t>(inventory + 0x9C2E0, Read<uint32_t>(inventory + 0x9C2E0) + 1);
		Write<uint8_t>(inventory + 0x9C2E4,
		               static_cast<uint8_t>(Read<uint8_t>(inventory + 0x9C2E4) | mask));
		Write<uint32_t>(inventory + 0x9C2DC, Read<uint32_t>(inventory + 0x9C2DC) + 1);
	}
	return added ? AddResult::Added : AddResult::Full;
}

// For the cheats that change data of the game rather than its code.
void Run() {
	using namespace std::chrono_literals;
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);

	constexpr uint64_t    FreeResolve = 0x32B3; // In the player: the game's own switch for it.
	constexpr uint32_t    SearchEvery = 150;    // Loads and deaths move the meter.
	std::vector<uint64_t> meters;
	uint32_t              until_search = 0;
	bool                  resolve_held = false;
	for (;;) {
		std::this_thread::sleep_for(30ms);
		if (g_add_wanted.exchange(false)) {
			g_add_result.store(AddResources());
			g_add_count.fetch_add(1);
		}
		const bool resolve       = g_resolve.load() != 0;
		const bool concentration = g_concentration.load() != 0;
		if (!concentration) {
			meters.clear();
			until_search = 0;
		}
		if (!resolve && !resolve_held && !concentration) {
			continue;
		}
		const auto hero = Hero();
		if (hero == 0) {
			continue;
		}
		if (resolve) {
			if (Read<uint8_t>(hero + FreeResolve) == 0) {
				Write<uint8_t>(hero + FreeResolve, 1);
			}
			resolve_held = true;
		} else if (resolve_held) {
			Write<uint8_t>(hero + FreeResolve, 0);
			resolve_held = false;
		}
		if (concentration) {
			if (until_search == 0) {
				meters       = FindConcentration(hero);
				until_search = SearchEvery;
			}
			until_search--;
			for (const auto meter: meters) {
				if (IsConcentration(meter, hero) && Read<float>(meter) < 1.0f) {
					Write<float>(meter, 1.0f);
				}
			}
		}
	}
}

// A page within reach of a five byte jump, for the jumps on to the hooks.
uint64_t AllocateNear(const Program& game) {
	constexpr uint64_t PageSize = 0x4000;
	constexpr uint64_t Step     = 0x10000;
	const auto         after    = (game.base_vaddr + game.mapped_size + Step - 1) & ~(Step - 1);
	for (uint64_t i = 1; i <= 256; i++) {
		for (const auto at: {game.base_vaddr - i * Step, after + (i - 1) * Step}) {
			const auto page = Libs::LibKernel::Memory::AllocateRuntimeMemory(
			    at, PageSize, Common::VirtualMemory::Mode::ExecuteReadWrite, "kyty_cheat_menu", true);
			if (page == at) {
				return page;
			}
			if (page != 0) {
				Libs::LibKernel::Memory::FreeGuestMemory(page, PageSize);
			}
		}
	}
	return 0;
}
#endif

} // namespace

bool MenuEnabled() noexcept {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_CHEAT_MENU");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

void Install(const Program& game) {
#if KYTY_CHEATS
	std::string title_id;
	std::string version;
	if (!MenuEnabled() || g_installed.load() ||
	    !SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id != "PPSA26344" ||
	    !SystemContentParamSfoGetString("APP_VER", &version) || version != "02.002.000") {
		return;
	}
	for (const auto& hook: Hooks()) {
		if (hook.at + hook.expected.size() > game.mapped_size ||
		    std::memcmp(reinterpret_cast<const void*>(game.base_vaddr + hook.at),
		                hook.expected.data(), hook.expected.size()) != 0) {
			Log::WriteToConsoleAndLog(
			    "Cheat menu: the code of the game is not what is expected, so there are no cheats.\n");
			return;
		}
	}
	const auto page = AllocateNear(game);
	if (page == 0) {
		Log::WriteToConsoleAndLog("Cheat menu: no memory near the game, so there are no cheats.\n");
		return;
	}

	g_base              = game.base_vaddr;
	g_cheat_hero_slot   = g_base + HeroSlot;
	g_cheat_mode_slot   = g_base + ModeByte;
	g_cheat_back_health = g_base + 0x14B2B12;

	g_cheat_back_stance_cost = g_base + 0x0CA8FA4;
	g_cheat_stance_store     = g_base + 0x0CA7AA0;
	g_cheat_back_purchase    = g_base + 0x0E5751C;
	g_cheat_back_coin        = g_base + 0x061C13B;
	g_cheat_back_ammo        = g_base + 0x0E31278;
	g_cheat_ret_purchase     = static_cast<uint32_t>(g_base + 0x0E5752E);
	g_cheat_ret_quest_a      = static_cast<uint32_t>(g_base + 0x13A38AE);
	g_cheat_ret_quest_b      = static_cast<uint32_t>(g_base + 0x13A3A63);
	g_cheat_ret_charge       = static_cast<uint32_t>(g_base + 0x1542560);

	auto jump = page;
	for (const auto& hook: Hooks()) {
		// jmp qword ptr [rip], then the address.
		std::array<uint8_t, 14> stub {0xFF, 0x25};
		const auto              code = reinterpret_cast<uint64_t>(hook.code);
		std::memcpy(stub.data() + 6, &code, sizeof(code));
		std::memcpy(reinterpret_cast<void*>(jump), stub.data(), stub.size());

		// jmp to it, and nothing in the rest of the instructions taken over.
		const auto           site = g_base + hook.at;
		std::vector<uint8_t> entry(hook.taken, 0x90);
		const auto           distance = static_cast<int32_t>(jump - (site + 5));
		entry[0]                      = 0xE9;
		std::memcpy(entry.data() + 1, &distance, sizeof(distance));
		std::memcpy(reinterpret_cast<void*>(site), entry.data(), entry.size());
		(void)Common::VirtualMemory::FlushInstructionCache(site, entry.size());

		g_written.emplace_back(site - 8, hook.taken + 16);
		jump += 16;
	}
	(void)Common::VirtualMemory::FlushInstructionCache(page, jump - page);
	g_written.emplace_back(page, 0x4000);

	g_installed.store(true);
	std::thread(Run).detach();
	Log::WriteToConsoleAndLog("Cheat menu: ready, press Home in the game.\n");
#else
	(void)game;
#endif
}

const std::vector<std::pair<uint64_t, uint64_t>>& Written() {
	return g_written;
}

bool Installed() noexcept {
	return g_installed.load();
}

bool IsOn(Id id) noexcept {
#if KYTY_CHEATS
	switch (id) {
		case Id::Health: return g_cheat_health.load() != 0;
		case Id::Resolve: return g_resolve.load() != 0;
		case Id::Stance: return g_cheat_stance.load() != 0;
		case Id::Concentration: return g_concentration.load() != 0;
		case Id::Ammo: return g_cheat_ammo.load() != 0;
		case Id::Purchases: return g_cheat_purchases.load() != 0;
		default: return false;
	}
#else
	(void)id;
	return false;
#endif
}

void Toggle(Id id) noexcept {
#if KYTY_CHEATS
	if (!Installed()) {
		return;
	}
	const uint8_t on = IsOn(id) ? 0 : 1;
	switch (id) {
		case Id::Health: g_cheat_health.store(on); break;
		case Id::Resolve: g_resolve.store(on); break;
		case Id::Stance: g_cheat_stance.store(on); break;
		case Id::Concentration: g_concentration.store(on); break;
		case Id::Ammo: g_cheat_ammo.store(on); break;
		case Id::Purchases: g_cheat_purchases.store(on); break;
		case Id::AddResources: g_add_wanted.store(true); break;
		default: break;
	}
#else
	(void)id;
#endif
}

AddResult LastAddResult() noexcept {
	return g_add_result.load();
}

uint32_t AddCount() noexcept {
	return g_add_count.load();
}

} // namespace Loader::Cheats
