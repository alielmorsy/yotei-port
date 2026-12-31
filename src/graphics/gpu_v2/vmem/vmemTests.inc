// Included by tests/GpuV2Tests.cpp. The faults in here are real ones.
#include "graphics/gpu_v2/exec/gpuV2Backend.h"
#include "graphics/gpu_v2/vmem/logFaultProfile.h"
#include "graphics/gpu_v2/vmem/osGuestMemory.h"
#include "graphics/gpu_v2/vmem/pageProtector.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <gtest/gtest.h>
#include <immintrin.h>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN // The rest has macros like `small`.
#include <windows.h>

namespace Kyty::GpuV2::VmemTests {

constexpr uint64_t PAGE = OsGuestMemory::PAGE_SIZE_BYTES;
constexpr uint64_t BASE = 0x20'0000'0000;

inline DWORD ProtectionOf(const void* at) {
	MEMORY_BASIC_INFORMATION info {};
	return VirtualQuery(at, &info, sizeof(info)) != 0 ? info.Protect : 0;
}

inline uint32_t Load32(const uint8_t* at) {
	return *reinterpret_cast<const volatile uint32_t*>(at);
}
inline void Store32(uint8_t* at, uint32_t value) {
	*reinterpret_cast<volatile uint32_t*>(at) = value;
}

// ---------------------------------------------------------------------------------------------------------
// PageProtector

struct Pages {
	explicit Pages(uint32_t count): size(count * PAGE) {
		base = static_cast<uint8_t*>(VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
	}
	~Pages() { VirtualFree(base, 0, MEM_RELEASE); }
	[[nodiscard]] uint8_t* At(uint32_t page) const { return base + page * PAGE; }

	uint64_t size;
	uint8_t* base = nullptr;
};

TEST(GpuV2PageProtector, CountsWatchersAndCallsOnlyForChanges) {
	const Pages   pages(8);
	PageProtector protector({.late_closes = false});
	protector.AddBlock(pages.base, pages.size);
	protector.Change(pages.At(1), 2 * PAGE, PageProtector::Stores, 0);
	EXPECT_EQ(ProtectionOf(pages.At(0)), DWORD {PAGE_READWRITE});
	EXPECT_EQ(ProtectionOf(pages.At(1)), DWORD {PAGE_READONLY});
	EXPECT_EQ(ProtectionOf(pages.At(2)), DWORD {PAGE_READONLY});
	protector.Change(pages.At(2), PAGE, PageProtector::Stores, 0); // The second one needs no call.
	EXPECT_EQ(protector.GetStats().virtual_protect_calls, 1u);
	protector.Change(pages.At(2), PAGE, PageProtector::Loads, 0);
	EXPECT_EQ(ProtectionOf(pages.At(2)), DWORD {PAGE_NOACCESS});
	EXPECT_TRUE(protector.Allows(pages.At(1), PAGE, false));
	EXPECT_FALSE(protector.Allows(pages.At(1), PAGE, true));
	EXPECT_FALSE(protector.Allows(pages.At(0), 8 * PAGE, false));
	protector.Change(pages.At(2), PAGE, 0, PageProtector::Both);
	EXPECT_EQ(ProtectionOf(pages.At(2)), DWORD {PAGE_READONLY}); // One is left.
	protector.Change(pages.At(1), 2 * PAGE, 0, PageProtector::Stores);
	EXPECT_EQ(ProtectionOf(pages.At(1)), DWORD {PAGE_READWRITE});
	EXPECT_EQ(ProtectionOf(pages.At(2)), DWORD {PAGE_READWRITE});
	EXPECT_EQ(protector.GetStats().virtual_protect_calls, 4u);
	EXPECT_EQ(protector.GetStats().pages_protected, 6u);
	protector.RemoveBlock(pages.base);
}

TEST(GpuV2PageProtector, AnOddStampVouchesForTheBytes) {
	const Pages   pages(1);
	PageProtector protector({.late_closes = true});
	protector.AddBlock(pages.base, pages.size);
	EXPECT_EQ(protector.Stamp(pages.base) % 2, 0u);
	protector.Change(pages.base, PAGE, PageProtector::Stores, 0);
	const uint32_t closed = protector.Stamp(pages.base);
	EXPECT_EQ(closed % 2, 1u);
	protector.NoteWrite(pages.base + 8, 4);
	EXPECT_EQ(protector.Stamp(pages.base), closed + 2);
	protector.Change(pages.base, PAGE, PageProtector::Loads, 0); // Late, but the GPU's bytes count from now on.
	EXPECT_EQ(protector.Stamp(pages.base) % 2, 0u);
	protector.Change(pages.base, PAGE, 0, PageProtector::Loads);
	EXPECT_EQ(protector.Stamp(pages.base) % 2, 1u);
	EXPECT_NE(protector.Stamp(pages.base), closed + 2);
	protector.Change(pages.base, PAGE, 0, PageProtector::Stores);
	EXPECT_EQ(protector.Stamp(pages.base) % 2, 0u);
	protector.RemoveBlock(pages.base);
}

// Closes page 0 and page gap + 1 late, with `gap` pages between them that are closed already.
inline uint64_t CallsOverGap(uint32_t gap, uint32_t most) {
	const Pages   pages(gap + 2);
	PageProtector protector({.late_closes = true, .max_gap_pages = most});
	protector.AddBlock(pages.base, pages.size);
	protector.Change(pages.base, pages.size, PageProtector::Stores, 0);
	protector.Change(pages.At(1), gap * PAGE, PageProtector::Loads, 0);
	protector.FinishCloses(protector.Closes());
	const auto before = protector.GetStats();
	protector.Change(pages.At(0), PAGE, PageProtector::Loads, 0);
	protector.Change(pages.At(gap + 1), PAGE, PageProtector::Loads, 0);
	EXPECT_EQ(ProtectionOf(pages.At(0)), DWORD {PAGE_READONLY}); // Too few to wake the thread.
	EXPECT_FALSE(protector.Allows(pages.At(0), 1, false));
	protector.FinishCloses(protector.Closes());
	EXPECT_EQ(ProtectionOf(pages.At(0)), DWORD {PAGE_NOACCESS});
	EXPECT_EQ(ProtectionOf(pages.At(gap + 1)), DWORD {PAGE_NOACCESS});
	const auto after = protector.GetStats();
	EXPECT_EQ(after.late_close_asked - before.late_close_asked, 2u);
	protector.RemoveBlock(pages.base);
	return after.late_close_made - before.late_close_made;
}

TEST(GpuV2PageProtector, OneLateCallCoversUpTo64ClosedPages) {
	EXPECT_EQ(CallsOverGap(1, 64), 1u);
	EXPECT_EQ(CallsOverGap(64, 64), 1u);
	EXPECT_EQ(CallsOverGap(65, 64), 2u);
	EXPECT_EQ(CallsOverGap(1, 0), 1u); // 0 is no limit.
	EXPECT_EQ(CallsOverGap(200, 0), 1u);
	EXPECT_EQ(CallsOverGap(200, 1024), 1u);
}

TEST(GpuV2PageProtector, NeverPassesOverAnOpenPage) {
	const Pages   pages(3);
	PageProtector protector({.late_closes = true});
	protector.AddBlock(pages.base, pages.size);
	protector.Change(pages.base, pages.size, PageProtector::Stores, 0);
	protector.Change(pages.At(0), PAGE, PageProtector::Loads, 0);
	protector.Change(pages.At(2), PAGE, PageProtector::Loads, 0);
	protector.FinishCloses(protector.Closes());
	EXPECT_EQ(ProtectionOf(pages.At(0)), DWORD {PAGE_NOACCESS});
	EXPECT_EQ(ProtectionOf(pages.At(1)), DWORD {PAGE_READONLY});
	EXPECT_EQ(ProtectionOf(pages.At(2)), DWORD {PAGE_NOACCESS});
	protector.RemoveBlock(pages.base);
}

TEST(GpuV2PageProtector, OnlyClosesLateWhereStoresFaultAlready) {
	const Pages   pages(2);
	PageProtector protector({.late_closes = true});
	protector.AddBlock(pages.base, pages.size);
	protector.Change(pages.At(0), PAGE, PageProtector::Both, 0);
	EXPECT_EQ(ProtectionOf(pages.At(0)), DWORD {PAGE_NOACCESS}); // A store in between would be lost.
	protector.Change(pages.At(1), PAGE, PageProtector::Stores, 0);
	protector.Change(pages.At(1), PAGE, PageProtector::Loads, 0);
	EXPECT_EQ(ProtectionOf(pages.At(1)), DWORD {PAGE_READONLY});
	// Opened before anybody closed it.
	const auto calls = protector.GetStats().virtual_protect_calls;
	protector.Change(pages.At(1), PAGE, 0, PageProtector::Loads);
	protector.FinishCloses(protector.Closes());
	EXPECT_EQ(ProtectionOf(pages.At(1)), DWORD {PAGE_READONLY});
	EXPECT_EQ(protector.GetStats().virtual_protect_calls, calls);
	protector.RemoveBlock(pages.base);
}

TEST(GpuV2PageProtector, ItsThreadClosesOnceThereAreEnough) {
	const Pages   pages(64);
	PageProtector protector({.late_closes = true, .max_gap_pages = 0});
	protector.AddBlock(pages.base, pages.size);
	protector.Change(pages.base, pages.size, PageProtector::Stores, 0);
	for (uint32_t i = 0; i < PageProtector::WAKE_AFTER; ++i) {
		protector.Change(pages.At(i * 2), PAGE, PageProtector::Loads, 0);
	}
	const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
	while (protector.GetStats().late_close_made < PageProtector::WAKE_AFTER && std::chrono::steady_clock::now() < end) {
		std::this_thread::yield();
	}
	EXPECT_EQ(protector.GetStats().late_close_made, uint64_t {PageProtector::WAKE_AFTER});
	EXPECT_EQ(ProtectionOf(pages.At(0)), DWORD {PAGE_NOACCESS});
	protector.RemoveBlock(pages.base);
}

TEST(GpuV2PageProtector, EveryBarrierHoldsBesideOtherThreads) {
	constexpr uint32_t THREADS = 3;
	constexpr uint32_t EACH    = 700; // Pages, so that they share regions.
	const Pages        pages(THREADS * EACH);
	PageProtector      protector({.late_closes = true});
	protector.AddBlock(pages.base, pages.size);
	protector.Change(pages.base, pages.size, PageProtector::Stores, 0);
	std::atomic<uint32_t>    open {0};
	std::vector<std::thread> threads;
	for (uint32_t t = 0; t < THREADS; ++t) {
		threads.emplace_back([&, t] {
			std::mt19937 random(t);
			for (int round = 0; round < 300; ++round) {
				const uint32_t first = t * EACH + random() % (EACH - 40);
				for (uint32_t i = 0; i < 10; ++i) {
					protector.Change(pages.At(first + i * 4), 2 * PAGE, PageProtector::Loads, 0);
				}
				protector.FinishCloses(protector.Closes());
				for (uint32_t i = 0; i < 10; ++i) {
					open += ProtectionOf(pages.At(first + i * 4 + 1)) == PAGE_NOACCESS ? 0 : 1;
					protector.Change(pages.At(first + i * 4), 2 * PAGE, 0, PageProtector::Loads);
					open += ProtectionOf(pages.At(first + i * 4)) == PAGE_READONLY ? 0 : 1;
				}
			}
		});
	}
	for (auto& thread: threads) {
		thread.join();
	}
	EXPECT_EQ(open, 0u);
	protector.RemoveBlock(pages.base);
}

// ---------------------------------------------------------------------------------------------------------
// OsGuestMemory with a renderer that only keeps a list of bytes

class FakeClient final: public IFaultClient {
public:
	explicit FakeClient(OsGuestMemory& memory): m_memory(memory) {}

	// The GPU writes these bytes. They are nowhere in guest memory until somebody asks for them.
	void Own(uint64_t vaddr, uint32_t size, uint8_t value) {
		for (uint32_t i = 0; i < size; ++i) {
			owned[vaddr + i] = value;
		}
		m_memory.ProtectRange(vaddr, size, true, true);
	}
	[[nodiscard]] bool Owns(uint64_t page) const {
		const auto next = owned.lower_bound(page & ~(PAGE - 1));
		return next != owned.end() && next->first < (page | (PAGE - 1)) + 1;
	}

	bool Load(uint64_t vaddr, void* dst, uint32_t size) override {
		loads++;
		BringBack(vaddr, size);
		return m_memory.Read(vaddr, dst, size);
	}
	bool Store(uint64_t vaddr, const void* src, uint64_t size) override {
		if (refuse_stores != 0) {
			refuse_stores--;
			return false;
		}
		stores.push_back({vaddr, size});
		for (uint64_t i = 0; i < size; ++i) {
			owned.erase(vaddr + i);
		}
		return m_memory.Write(vaddr, src, size);
	}
	void OpenForStore(GuestRange range) override {
		opened.push_back(range);
		BringBack(range.address & ~(PAGE - 1), PAGE);
		m_memory.UnprotectRange(range.address, range.size);
	}
	bool OpenHotPage(GuestRange written) override {
		hot.push_back(written);
		return !Owns(written.address) && m_memory.UnprotectRange(written.address, written.size);
	}

	std::map<uint64_t, uint8_t> owned;
	uint64_t                    loads         = 0;
	uint32_t                    refuse_stores = 0;
	std::vector<GuestRange>     stores;
	std::vector<GuestRange>     opened;
	std::vector<GuestRange>     hot;

private:
	void BringBack(uint64_t vaddr, uint64_t size) {
		for (uint64_t at = vaddr; at < vaddr + size; ++at) {
			if (const auto it = owned.find(at); it != owned.end()) {
				m_memory.Write(at, &it->second, 1);
				owned.erase(it);
			}
		}
		for (uint64_t page = vaddr & ~(PAGE - 1); page < vaddr + size; page += PAGE) {
			if (!Owns(page) && !m_memory.Allows(page, PAGE, false)) {
				m_memory.ProtectRange(page, PAGE, false, true);
			}
		}
	}

	OsGuestMemory& m_memory;
};

struct FakeGuest {
	explicit FakeGuest(uint32_t pages = 4, GpuV2Config config = {}): memory(config), client(memory) {
		EXPECT_TRUE(memory.MapRegion(BASE, pages * PAGE));
		std::string err;
		EXPECT_TRUE(memory.Initialize(client, &err)) << err;
		at = memory.GuestPtr(BASE);
	}
	OsGuestMemory memory;
	FakeClient    client;
	uint8_t*      at = nullptr;
};

TEST(GpuV2Vmem, MapsTwiceAndCountsMappings) {
	OsGuestMemory memory({});
	EXPECT_FALSE(memory.MapRegion(BASE, 0));
	EXPECT_EQ(memory.MappingGeneration(BASE), 0u);
	ASSERT_TRUE(memory.MapRegion(BASE + 5, PAGE)); // Two pages.
	ASSERT_TRUE(memory.MapRegion(BASE + 2 * PAGE, PAGE));
	EXPECT_FALSE(memory.MapRegion(BASE + PAGE, PAGE));
	EXPECT_FALSE(memory.MapRegion(BASE - PAGE, 2 * PAGE));
	Store32(memory.GuestPtr(BASE + 0x10), 77);
	EXPECT_EQ(Load32(memory.BackingPtr(BASE + 0x10)), 77u);
	// Over the border of two regions.
	const std::array<uint32_t, 4> words {1, 2, 3, 4};
	std::array<uint32_t, 4>       back {};
	EXPECT_TRUE(memory.Write(BASE + 2 * PAGE - 8, words.data(), 16));
	EXPECT_TRUE(memory.Read(BASE + 2 * PAGE - 8, back.data(), 16));
	EXPECT_EQ(back, words);
	EXPECT_EQ(Load32(memory.GuestPtr(BASE + 2 * PAGE)), 3u);
	EXPECT_FALSE(memory.Read(BASE + 3 * PAGE - 8, back.data(), 16));
	EXPECT_FALSE(memory.ProtectRange(BASE + 2 * PAGE, 2 * PAGE, true, true));

	const uint64_t first = memory.MappingGeneration(BASE);
	EXPECT_TRUE(memory.UnmapRegion(BASE));
	EXPECT_FALSE(memory.UnmapRegion(BASE));
	EXPECT_EQ(memory.GuestPtr(BASE), nullptr);
	const uint64_t unmapped = memory.MappingGeneration(BASE);
	EXPECT_GT(unmapped, first);
	ASSERT_TRUE(memory.MapRegion(BASE, 2 * PAGE));
	EXPECT_GT(memory.MappingGeneration(BASE), unmapped);
	EXPECT_EQ(Load32(memory.GuestPtr(BASE + 0x10)), 0u);
	// The renderer's own access does not care.
	EXPECT_TRUE(memory.ProtectRange(BASE, PAGE, true, true));
	EXPECT_TRUE(memory.Write(BASE, words.data(), 16));
	EXPECT_TRUE(memory.Read(BASE, back.data(), 16));
	EXPECT_TRUE(memory.UnmapRegion(BASE));
}

TEST(GpuV2Vmem, RealFaultsReachTheRendererOnce) {
	FakeGuest guest;
	guest.memory.ProtectRange(BASE, PAGE, false, true);
	Store32(guest.at + 0x20, 5);
	Store32(guest.at + 0x24, 6);
	auto stats = guest.memory.GetStats();
	EXPECT_EQ(stats.hw_write_faults, 1u);
	EXPECT_EQ(stats.stores_in_place, 0u); // The page had nothing of the GPU, so it is open now.
	ASSERT_EQ(guest.client.opened.size(), 1u);
	EXPECT_EQ(guest.client.opened[0].address, BASE + 0x20);
	EXPECT_EQ(Load32(guest.memory.BackingPtr(BASE + 0x20)), 5u);

	guest.client.Own(BASE + PAGE + 0x40, 4, 0x11);
	EXPECT_EQ(Load32(guest.at + PAGE + 0x40), 0x11111111u);
	EXPECT_EQ(Load32(guest.at + PAGE + 0x40), 0x11111111u);
	stats = guest.memory.GetStats();
	EXPECT_EQ(stats.hw_read_faults, 1u);
	EXPECT_EQ(stats.loads_in_place, 1u);
	EXPECT_GT(stats.fault_total_us, 0.0);
	EXPECT_EQ(ProtectionOf(guest.at + PAGE), DWORD {PAGE_READONLY});
}

// Our handler has to leave the faults of others to them.
inline uint8_t*          g_other       = nullptr;
inline std::atomic<int>  g_other_calls = 0;
inline LONG CALLBACK FixOther(EXCEPTION_POINTERS* exception) {
	if (exception->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
	    exception->ExceptionRecord->ExceptionInformation[1] != reinterpret_cast<uintptr_t>(g_other)) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	g_other_calls++;
	DWORD old = 0;
	VirtualProtect(g_other, PAGE, PAGE_READWRITE, &old);
	return EXCEPTION_CONTINUE_EXECUTION;
}

TEST(GpuV2Vmem, LeavesOtherFaultsAlone) {
	const Pages pages(1);
	DWORD       old = 0;
	g_other         = pages.base;
	void* const handler = AddVectoredExceptionHandler(0, FixOther); // After ours.
	{
		FakeGuest first;
		FakeGuest second;
		VirtualProtect(pages.base, PAGE, PAGE_NOACCESS, &old);
		Store32(pages.base, 3);
		EXPECT_EQ(g_other_calls, 1);
		EXPECT_EQ(first.memory.GetStats().hw_write_faults + second.memory.GetStats().hw_write_faults, 0u);
		// Each of the two gets its own.
		second.client.Own(BASE, 4, 1);
		EXPECT_EQ(Load32(second.at), 0x01010101u);
		EXPECT_EQ(first.memory.GetStats().hw_read_faults, 0u);
		EXPECT_EQ(second.memory.GetStats().hw_read_faults, 1u);
		// Without a client its view is memory like any other.
		first.memory.Shutdown();
		first.memory.ProtectRange(BASE, PAGE, true, true);
		g_other = first.at;
		Store32(first.at, 4);
		EXPECT_EQ(g_other_calls, 2);
		EXPECT_EQ(first.memory.GetStats().hw_write_faults, 0u);
	}
	RemoveVectoredExceptionHandler(handler);
}

// Each instruction once on open memory and once on a page that also has bytes of the GPU. It has to do the same,
// and must not open the page.
#define CHECK_STORE(instruction, constraint, type, value, bytes)                                              \
	{                                                                                                         \
		const type           source = value;                                                                  \
		alignas(32) uint8_t  plain[32] {};                                                                    \
		__asm__ volatile(instruction : "=m"(plain) : constraint(source));                                     \
		uint8_t* const       to     = guest.at + 0x800;                                                       \
		std::memset(guest.memory.BackingPtr(BASE + 0x800), 0, 32);                                            \
		const uint64_t       before = guest.memory.GetStats().stores_in_place;                                \
		__asm__ volatile(instruction : "=m"(*reinterpret_cast<uint8_t(*)[32]>(to)) : constraint(source));     \
		EXPECT_EQ(guest.memory.GetStats().stores_in_place, before + 1) << instruction;                        \
		EXPECT_EQ(std::memcmp(plain, guest.memory.BackingPtr(BASE + 0x800), 32), 0) << instruction;           \
		EXPECT_EQ(guest.client.stores.back(), (GuestRange {BASE + 0x800, bytes})) << instruction;             \
		EXPECT_FALSE(guest.memory.Allows(BASE, PAGE, false)) << instruction;                                  \
	}

#define CHECK_LOAD(instruction, constraint, type, old)                                                        \
	{                                                                                                         \
		type           plain = old;                                                                           \
		type           got   = old;                                                                           \
		const uint64_t before = guest.memory.GetStats().loads_in_place;                                       \
		__asm__ volatile(instruction : "+" constraint(plain) : "m"(pattern));                                 \
		__asm__ volatile(instruction : "+" constraint(got)                                                    \
		                 : "m"(*reinterpret_cast<const uint8_t(*)[32]>(guest.at + 0x400)));                   \
		EXPECT_EQ(guest.memory.GetStats().loads_in_place, before + 1) << instruction;                         \
		EXPECT_EQ(std::memcmp(&plain, &got, sizeof(type)), 0) << instruction;                                 \
		EXPECT_FALSE(guest.memory.Allows(BASE, PAGE, false)) << instruction;                                  \
	}

struct MixedPage: FakeGuest {
	MixedPage() {
		for (uint32_t i = 0; i < 32; ++i) {
			pattern[i] = static_cast<uint8_t>(0x83 + i * 37);
		}
		memory.Write(BASE + 0x400, pattern, sizeof(pattern));
		memory.Write(BASE + 0x100, pattern, 8); // The guest's old bytes under those of the GPU.
		client.Own(BASE + 0x100, 8, 0xAB);
		memory.FinishCloses();
	}
	alignas(32) uint8_t pattern[32] {};
};

TEST(GpuV2Vmem, StoresInPlaceLikeTheInstructions) {
	MixedPage      page;
	auto&          guest = static_cast<FakeGuest&>(page);
	const uint64_t bits  = 0x8877665544332211ull;
	const __m256i  wide  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(page.pattern));
	const __m128i  half  = _mm256_castsi256_si128(wide);
	CHECK_STORE("movb %b1, %0", "q", uint64_t, bits, 1);
	CHECK_STORE("movb %h1, %0", "Q", uint64_t, bits, 1);
	CHECK_STORE("movw %w1, %0", "r", uint64_t, bits, 2);
	CHECK_STORE("movl %k1, %0", "r", uint64_t, bits, 4);
	CHECK_STORE("movq %1, %0", "r", uint64_t, bits, 8);
	CHECK_STORE("movntiq %1, %0", "r", uint64_t, bits, 8);
	CHECK_STORE("movb $0x91, %0", "r", uint64_t, bits, 1);
	CHECK_STORE("movw $0x9182, %0", "r", uint64_t, bits, 2);
	CHECK_STORE("movl $0x91827364, %0", "r", uint64_t, bits, 4);
	CHECK_STORE("movq $-5, %0", "r", uint64_t, bits, 8);
	CHECK_STORE("movdqu %1, %0", "x", __m128i, half, 16);
	CHECK_STORE("movdqa %1, %0", "x", __m128i, half, 16);
	CHECK_STORE("movups %1, %0", "x", __m128i, half, 16);
	CHECK_STORE("movaps %1, %0", "x", __m128i, half, 16);
	CHECK_STORE("movntps %1, %0", "x", __m128i, half, 16);
	CHECK_STORE("movss %1, %0", "x", __m128i, half, 4);
	CHECK_STORE("movsd %1, %0", "x", __m128i, half, 8);
	CHECK_STORE("movd %1, %0", "x", __m128i, half, 4);
	CHECK_STORE("movq %1, %0", "x", __m128i, half, 8);
	CHECK_STORE("movlps %1, %0", "x", __m128i, half, 8);
	CHECK_STORE("movhps %1, %0", "x", __m128i, half, 8);
	CHECK_STORE("vmovdqu %1, %0", "x", __m128i, half, 16);
	CHECK_STORE("vmovss %1, %0", "x", __m128i, half, 4);
	CHECK_STORE("vmovq %1, %0", "x", __m128i, half, 8);
	CHECK_STORE("vmovdqu %1, %0", "x", __m256i, wide, 32);
	CHECK_STORE("vmovaps %1, %0", "x", __m256i, wide, 32);
	EXPECT_EQ(page.client.opened.size(), 0u);
	EXPECT_EQ(page.client.owned.size(), 8u); // Nothing brought the GPU's bytes back, and nobody could see the old ones.
}

TEST(GpuV2Vmem, LoadsInPlaceLikeTheInstructions) {
	MixedPage      page;
	auto&          guest   = static_cast<FakeGuest&>(page);
	const auto&    pattern = page.pattern;
	const uint64_t old     = 0x1234567890ABCDEFull;
	const __m256i  wide    = _mm256_set1_epi8(0x5A);
	const __m128i  half    = _mm_set1_epi8(0x5A);
	CHECK_LOAD("movb %1, %b0", "q", uint64_t, old);
	CHECK_LOAD("movb %1, %h0", "Q", uint64_t, old);
	CHECK_LOAD("movw %1, %w0", "r", uint64_t, old);
	CHECK_LOAD("movl %1, %k0", "r", uint64_t, old);
	CHECK_LOAD("movq %1, %0", "r", uint64_t, old);
	CHECK_LOAD("movzbl %1, %k0", "r", uint64_t, old);
	CHECK_LOAD("movzwl %1, %k0", "r", uint64_t, old);
	CHECK_LOAD("movsbl %1, %k0", "r", uint64_t, old);
	CHECK_LOAD("movswl %1, %k0", "r", uint64_t, old);
	CHECK_LOAD("movsbw %1, %w0", "r", uint64_t, old);
	CHECK_LOAD("movsbq %1, %0", "r", uint64_t, old);
	CHECK_LOAD("movslq %1, %0", "r", uint64_t, old);
	CHECK_LOAD("movdqu %1, %0", "x", __m128i, half);
	CHECK_LOAD("movaps %1, %0", "x", __m128i, half);
	CHECK_LOAD("movss %1, %0", "x", __m128i, half);
	CHECK_LOAD("movsd %1, %0", "x", __m128i, half);
	CHECK_LOAD("movd %1, %0", "x", __m128i, half);
	CHECK_LOAD("movq %1, %0", "x", __m128i, half);
	CHECK_LOAD("movdqu %1, %x0", "x", __m256i, wide); // Keeps the upper half,
	CHECK_LOAD("vmovdqu %1, %x0", "x", __m256i, wide); // and this one clears it.
	CHECK_LOAD("vmovss %1, %x0", "x", __m256i, wide);
	CHECK_LOAD("vmovdqu %1, %0", "x", __m256i, wide);
	CHECK_LOAD("vmovups %1, %0", "x", __m256i, wide);
	EXPECT_EQ(page.client.owned.size(), 8u);
	// Those of the GPU itself.
	EXPECT_EQ(Load32(page.at + 0x100), 0xABABABABu);
	EXPECT_EQ(page.client.owned.size(), 4u);
	EXPECT_FALSE(page.memory.Allows(BASE, PAGE, false));
}

TEST(GpuV2Vmem, FindsEveryKindOfAddress) {
	MixedPage      page;
	const uint8_t* base     = page.at + 0x400 - 0x123;
	uint32_t       expected = 0;
	std::memcpy(&expected, page.pattern, 4);
	uint32_t got = 0;
	uint64_t index = 0x20;
	const uint8_t* moved = page.at + 0x400 - 0x20 * 4;
	__asm__ volatile("movl 0x123(%1), %0" : "=r"(got) : "r"(base));
	EXPECT_EQ(got, expected);
	__asm__ volatile("movl (%1,%2,4), %0" : "=r"(got) : "r"(moved), "r"(index));
	EXPECT_EQ(got, expected);
	__asm__ volatile("movq %1, %%r12\n\tmovq %2, %%r13\n\tmovl 0x8(%%r12,%%r13,4), %%r14d\n\tmovl %%r14d, %0"
	                 : "=r"(got) : "r"(moved - 8), "r"(index) : "r12", "r13", "r14");
	EXPECT_EQ(got, expected);
	__asm__ volatile("movq %1, %%r13\n\tmovl (%%r13), %0" : "=r"(got) : "r"(page.at + 0x400) : "r13");
	EXPECT_EQ(got, expected);
	__asm__ volatile("movl (,%1,8), %0" : "=r"(got) : "r"(reinterpret_cast<uintptr_t>(page.at + 0x400) / 8));
	EXPECT_EQ(got, expected);
	EXPECT_EQ(page.memory.GetStats().loads_in_place, 5u);
}

TEST(GpuV2Vmem, OpensForOtherInstructionsWithTheGpusBytesInPlace) {
	MixedPage page;
	uint32_t  sum = 1;
	__asm__ volatile("addl %1, %0" : "+r"(sum) : "m"(*reinterpret_cast<uint32_t*>(page.at + 0x100)) : "cc");
	EXPECT_EQ(sum, 0xABABABACu);
	EXPECT_EQ(page.memory.GetStats().loads_in_place, 0u);
	EXPECT_TRUE(page.memory.Allows(BASE, PAGE, false));

	page.client.Own(BASE + 0x100, 8, 0xCD);
	__asm__ volatile("lock incl %0" : "+m"(*reinterpret_cast<uint32_t*>(page.at + 0x104)) : : "cc");
	EXPECT_EQ(page.memory.GetStats().stores_in_place, 0u);
	EXPECT_EQ(Load32(page.at + 0x100), 0xCDCDCDCDu);
	EXPECT_EQ(Load32(page.at + 0x104), 0xCDCDCDCEu);
}

TEST(GpuV2Vmem, SwitchesTurnTheWaysInPlaceOff) {
	GpuV2Config config;
	config.vmem_load_in_place  = false;
	config.vmem_store_in_place = false;
	config.vmem_late_closes    = false;
	FakeGuest guest(4, config);
	guest.client.Own(BASE + 0x100, 8, 0x22);
	EXPECT_EQ(Load32(guest.at + 0x800), 0u);
	EXPECT_TRUE(guest.client.owned.empty());
	EXPECT_EQ(ProtectionOf(guest.at), DWORD {PAGE_READONLY});
	guest.client.Own(BASE + 0x100, 8, 0x33);
	Store32(guest.at + 0x800, 9);
	EXPECT_EQ(ProtectionOf(guest.at), DWORD {PAGE_READWRITE});
	EXPECT_EQ(Load32(guest.at + 0x100), 0x33333333u);
	const auto stats = guest.memory.GetStats();
	EXPECT_EQ(stats.loads_in_place + stats.stores_in_place + stats.late_close_asked, 0u);
}

TEST(GpuV2Vmem, AccessesOverTwoPages) {
	FakeGuest guest;
	guest.client.Own(BASE + 0x100, 4, 1);
	guest.client.Own(BASE + PAGE + 0x100, 4, 2);
	const __m128i value = _mm_set1_epi32(0x01020304);
	__asm__ volatile("vmovdqu %1, %0" : "=m"(*reinterpret_cast<__m128i_u*>(guest.at + PAGE - 4)) : "x"(value));
	__m128i back = _mm_setzero_si128();
	__asm__ volatile("vmovdqu %1, %0" : "=x"(back) : "m"(*reinterpret_cast<__m128i_u*>(guest.at + PAGE - 4)));
	EXPECT_EQ(std::memcmp(&value, &back, 16), 0);
	EXPECT_EQ(guest.client.owned.size(), 8u);
	const auto stats = guest.memory.GetStats();
	EXPECT_EQ(stats.stores_in_place, 1u);
	EXPECT_EQ(stats.loads_in_place, 1u);
}

TEST(GpuV2Vmem, WritesOfTheRendererComeAfterTheLateCloses) {
	FakeGuest guest;
	guest.memory.ProtectRange(BASE, PAGE, false, true);
	guest.client.Own(BASE + 0x100, 4, 7); // Late.
	EXPECT_EQ(ProtectionOf(guest.at), DWORD {PAGE_READONLY});
	const uint32_t label = 1;
	guest.memory.Write(BASE + PAGE, &label, 4);
	EXPECT_EQ(ProtectionOf(guest.at), DWORD {PAGE_NOACCESS});
	EXPECT_EQ(Load32(guest.at + 0x100), 0x07070707u);
	// A store of the guest itself is no signal.
	guest.memory.ProtectRange(BASE + 2 * PAGE, PAGE, false, true);
	guest.client.Own(BASE + 3 * PAGE, 4, 7);
	guest.client.Own(BASE + 2 * PAGE + 0x100, 4, 7);
	Store32(guest.at + 3 * PAGE + 0x80, 1);
	EXPECT_EQ(guest.memory.GetStats().stores_in_place, 1u);
	EXPECT_EQ(ProtectionOf(guest.at + 2 * PAGE), DWORD {PAGE_READONLY});
}

// ---------------------------------------------------------------------------------------------------------
// Fast writes

// No period of a power of two, as that would hide a wrong shift.
inline std::vector<uint8_t> Pattern(size_t size, uint32_t seed) {
	std::vector<uint8_t> bytes(size);
	std::mt19937         random(seed);
	std::ranges::generate(bytes, [&] { return static_cast<uint8_t>(random() >> 13); });
	return bytes;
}

TEST(GpuV2Vmem, FastWritesCauseNoFaults) {
	FakeGuest  guest(6);
	const auto bytes = Pattern(3 * PAGE, 1);
	auto       want  = std::vector<uint8_t>(6 * PAGE);
	guest.memory.ProtectRange(BASE, 6 * PAGE, false, true);
	guest.client.Own(BASE + PAGE + 0x20, 4, 9); // The copy replaces it.
	guest.memory.FastMemcpy(guest.at + 100, bytes.data(), 2 * PAGE + 50);
	std::memcpy(want.data() + 100, bytes.data(), 2 * PAGE + 50);
	guest.memory.FastMemset(guest.at + 4 * PAGE - 10, 0x77, PAGE);
	std::memset(want.data() + 4 * PAGE - 10, 0x77, PAGE);
	const auto stats = guest.memory.GetStats();
	EXPECT_EQ(stats.hw_write_faults + stats.hw_read_faults, 0u);
	EXPECT_EQ(stats.fast_writes_ops, 2u);
	EXPECT_EQ(stats.fast_writes_bytes, 3 * PAGE + 50);
	EXPECT_EQ(stats.fast_writes_gpu, 1u);
	EXPECT_EQ(stats.fast_writes_fallbacks, 0u);
	EXPECT_EQ(std::memcmp(guest.memory.BackingPtr(BASE), want.data(), want.size()), 0);
	// From a closed page too.
	guest.client.Own(BASE + 5 * PAGE + 0x20, 4, 0x3C);
	guest.memory.FastMemcpy(guest.at + 0x400, guest.at + 5 * PAGE, 0x100);
	EXPECT_EQ(Load32(guest.memory.BackingPtr(BASE + 0x420)), 0x3C3C3C3Cu);
	EXPECT_EQ(guest.memory.GetStats().hw_read_faults, 0u);
	// To anything else they are what their names say.
	std::vector<uint8_t> plain(100);
	guest.memory.FastMemcpy(plain.data(), bytes.data(), plain.size());
	EXPECT_EQ(std::memcmp(plain.data(), bytes.data(), plain.size()), 0);
	EXPECT_EQ(guest.memory.GetStats().fast_writes_ops, 3u);
}

// Review-2 point A of research/agy-writes: only the stored bytes are named, never what lies beside them.
TEST(GpuV2Vmem, AHotPageOpensForTheStoredBytesOnly) {
	// The count is kept by thread and place in this process, so not a page that the other tests write.
	FakeGuest          guest(16);
	constexpr uint64_t AT = BASE + 12 * PAGE;
	uint8_t* const     to = guest.memory.GuestPtr(AT);
	guest.memory.ProtectRange(AT, PAGE, false, true);
	const uint32_t value = 0x55667788;
	for (uint32_t i = 0; i < OsGuestMemory::OPEN_AFTER; ++i) {
		EXPECT_FALSE(guest.memory.Allows(AT, PAGE, true)) << i;
		guest.memory.FastMemcpy(to + 0x200 + i * 8, &value, 4);
	}
	ASSERT_EQ(guest.client.hot.size(), 1u);
	EXPECT_EQ(guest.client.hot[0], (GuestRange {AT + 0x200 + (OsGuestMemory::OPEN_AFTER - 1) * 8, 4}));
	EXPECT_TRUE(guest.memory.Allows(AT, PAGE, true));
	EXPECT_EQ(guest.memory.GetStats().fast_writes_hot_opens, 1u);
	for (const auto& store: guest.client.stores) {
		EXPECT_EQ(store.size, 4u);
	}
	// Never one with bytes of the GPU.
	guest.client.Own(AT + PAGE + 0x100, 4, 3);
	for (uint32_t i = 0; i < 3 * OsGuestMemory::OPEN_AFTER; ++i) {
		guest.memory.FastMemcpy(to + PAGE + 0x200, &value, 4);
	}
	EXPECT_EQ(guest.client.hot.size(), 1u);
	EXPECT_EQ(guest.client.owned.size(), 4u);
}

// Review-2 point B: a part that the renderer refuses is stored from the copy, as the source may be gone.
TEST(GpuV2Vmem, OverlappingMovesSurviveARefusedPart) {
	for (const int64_t shift: {-300ll, 300ll, -4096ll - 77, 5000ll}) {
		for (uint32_t refused = 0; refused < 5; ++refused) {
			FakeGuest guest(8);
			auto      want = Pattern(8 * PAGE, 7);
			guest.memory.Write(BASE, want.data(), want.size());
			guest.memory.ProtectRange(BASE, 8 * PAGE, false, true);
			for (uint64_t page = 0; page < 8; ++page) {
				guest.client.Own(BASE + page * PAGE + 0xF00, 4, static_cast<uint8_t>(0xC0 + page));
				std::memset(want.data() + page * PAGE + 0xF00, static_cast<int>(0xC0 + page), 4);
			}
			guest.memory.FinishCloses();
			const uint64_t from = 2 * PAGE - 123;
			const uint64_t to   = static_cast<uint64_t>(static_cast<int64_t>(from) + shift);
			guest.client.refuse_stores = refused;
			guest.memory.FastMemmove(guest.at + to, guest.at + from, 3 * PAGE);
			std::memmove(want.data() + to, want.data() + from, 3 * PAGE);
			guest.client.refuse_stores = 0;
			std::vector<uint8_t> got(want.size());
			std::memcpy(got.data(), guest.at, got.size());
			EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size()), 0) << shift << " " << refused;
			EXPECT_EQ(guest.memory.GetStats().fast_writes_fallbacks != 0, refused != 0);
		}
	}
}

// ---------------------------------------------------------------------------------------------------------
// The log

// Two blocks of s28_user_2335.err, and before them one from loading.
constexpr const char* LOG = R"(
[PERF_DIAG] heap 0 before shader warm-up: 3294.5 MB, 1664.0 MB in blocks
[PERF_DIAG 2.00s] gc_calls=1 (0.5/s) ordered_append=0 dispatches (0 groups)
  STORES_IN_PLACE: 9.0/s of 9.0/s write faults on GPU data (bulk 0.0/s, other 0.0/s) | buffer copies 0.0/s | same page read back later 0.0/s
  DRAW_RUNS per frame: noted 12.0, prepared by other threads 0.0, wrong 0
  GPU_TIME: busy=600.0 ms/s (10.0 ms/frame) | submits=1.0/s (avg 0.42 ms/submit) | untimed=0
[PERF_DIAG 2.02s] gc_calls=49 (24.3/s) ordered_append=0 dispatches (0 groups)
  WAITS:
    ReadbackGuestFault  :     99 waits (  49.1/s) |     3.6 ms/s (avg 0.07 ms)
  BUFFER_DOWNLOADS:
    ReadbackGuestFault  :    573 calls ( 284.3/s) |   40.67 MB/s
    ReadbackGuestWrite  :    146 calls (  72.4/s) |   11.27 MB/s
  STORES_IN_PLACE: 37052.1/s of 37150.4/s write faults on GPU data (bulk 93.3/s, other 5.0/s) | buffer copies 12604.4/s | same page read back later 63.5/s
  FAST_WRITES: libc=122532.8/s (54012.3 KB/s) agc=42778.8/s (404.7 KB/s) | ro=176967.7/s gpu=7299.6/s opened=5046.8/s inval=51895.9/s fallback=0.0/s | checked 0 wrong 0
  LOADS_IN_PLACE: 2598.6/s of 3303.2/s read faults on GPU data (bulk 0.0/s) | checked 0 wrong 0
  COMPUTE per frame: dispatches=2142.1 (not ordered by the guest 2028.1) overlapped=1880.2
  BDA_SYNCS per frame by what came before: submission x13.9 (with pages 12.9) 2.31 ms | WAIT_REG_MEM x6.0 (with pages 5.1) 0.24 ms | semaphore x0.0 (with pages 0.0) 0.00 ms | other packet x9.0 (with pages 3.7) 0.44 ms | nothing x3.4 (with pages 1.7) 0.42 ms
  DRAW_RUNS per frame: noted 1688.1, prepared by other threads 1600.2, wrong 0 | with dispatches: fetched ahead 3007.7, waited for a thread 82.9 times
  GPU_CLOSES per frame: 354.8 ranges closed for GPU writes, 138.5 if each submission closed its own at once | PLAIN_READS: 0.0, wrong 0
  READBACK_SITES (232 64K blocks): 0x201d590000/ReadbackGuestFault x521 0x2009770000/ReadbackGuestFault x185 0x2002a70000/ReadbackGuestFault x179 0x2016020000/ReadbackGuestFault x27 0x502ee00000/ReadbackSrt x25
  LATE_CLOSES per frame: 571.2 asked for, 234.8 calls made, 182.5 of them on their own thread | waited for it 4.1 times | asked during a call 116.6 times | wrong 0
  GPU_TIME: busy=635.9 ms/s (28.7 ms/frame) | submits=1499.9/s (avg 0.42 ms/submit) | untimed=0
  ASYNC_COMPUTE per frame: submits=3.36 dispatches=48.4 busy=5.18 ms, 3.11 of it beside graphics work
)";

TEST(GpuV2LogProfile, ReadsABlockFromPlay) {
	std::istringstream in {std::string(LOG)};
	LogFaultProfile    log;
	std::string        err;
	ASSERT_TRUE(LogFaultProfile::Parse(in, log, &err)) << err;
	const double fps = 635.9 / 28.7;
	EXPECT_EQ(log.blocks, 1u);
	EXPECT_NEAR(log.fps, fps, 1e-9);
	EXPECT_NEAR(log.write_faults, 37150.4 / fps, 1e-6);
	EXPECT_NEAR(log.stores_in_place, 37052.1 / fps, 1e-6);
	EXPECT_NEAR(log.buffer_copies, 12604.4 / fps, 1e-6);
	EXPECT_NEAR(log.same_page_reads, 63.5 / fps, 1e-6);
	EXPECT_NEAR(log.read_faults, 3303.2 / fps, 1e-6);
	EXPECT_NEAR(log.loads_in_place, 2598.6 / fps, 1e-6);
	EXPECT_NEAR(log.libc_calls, 122532.8 / fps, 1e-6);
	EXPECT_NEAR(log.libc_kb, 54012.3 / fps, 1e-6);
	EXPECT_NEAR(log.agc_calls, 42778.8 / fps, 1e-6);
	EXPECT_NEAR(log.agc_kb, 404.7 / fps, 1e-6);
	EXPECT_NEAR(log.closed_parts, 176967.7 / fps, 1e-6);
	EXPECT_NEAR(log.gpu_parts, 7299.6 / fps, 1e-6);
	EXPECT_NEAR(log.opened_pages, 5046.8 / fps, 1e-6);
	EXPECT_NEAR(log.invalidated, 51895.9 / fps, 1e-6);
	EXPECT_NEAR(log.readback_loads, 284.3 / fps, 1e-6); // Not the waits of the same name.
	EXPECT_NEAR(log.readback_stores, 72.4 / fps, 1e-6);
	EXPECT_NEAR(log.bda_syncs, 13.9 + 6.0 + 9.0 + 3.4, 1e-9);
	EXPECT_EQ(log.late_asked, 571.2);
	EXPECT_EQ(log.late_made, 234.8);
	EXPECT_EQ(log.gpu_ranges, 354.8);
	EXPECT_EQ(log.draws, 1688.1);
	EXPECT_EQ(log.dispatches, 2142.1); // Not those of ASYNC_COMPUTE.
	EXPECT_NEAR(log.site_shares[0], 521.0 / 912.0, 1e-9);
	EXPECT_NEAR(log.site_shares[3], 27.0 / 912.0, 1e-9);
	EXPECT_EQ(log.site_shares[4], 0.0);
}

TEST(GpuV2LogProfile, RefusesALogWithoutPlay) {
	std::istringstream in {std::string("[PERF_DIAG] heap 0\n[PERF_DIAG 2.00s] x\n  DRAW_RUNS per frame: noted 900.0\n")};
	LogFaultProfile    log;
	std::string        err;
	EXPECT_FALSE(LogFaultProfile::Parse(in, log, &err));
	EXPECT_FALSE(err.empty());
	EXPECT_FALSE(LogFaultProfile::ParseFile("there/is/no.log", log, &err));
}

TEST(GpuV2LogProfile, TheBuiltInOneIsBetweenItsLogs) {
	const std::string folder = "G:/Games/yotei_night_test/logs/";
	if (!std::filesystem::exists(folder + "s28_user_2335.err") || !std::filesystem::exists(folder + "pgo_inplace.err")) {
		GTEST_SKIP() << "the logs are not here";
	}
	LogFaultProfile first;
	LogFaultProfile second;
	std::string     err;
	ASSERT_TRUE(LogFaultProfile::ParseFile(folder + "s28_user_2335.err", first, &err)) << err;
	ASSERT_TRUE(LogFaultProfile::ParseFile(folder + "pgo_inplace.err", second, &err)) << err;
	EXPECT_GT(first.blocks, 50u);
	EXPECT_GT(second.blocks, 50u);
	const auto built_in = LogFaultProfile::Default();
	for (const auto field: {&LogFaultProfile::fps, &LogFaultProfile::write_faults, &LogFaultProfile::stores_in_place,
	                        &LogFaultProfile::buffer_copies, &LogFaultProfile::same_page_reads,
	                        &LogFaultProfile::read_faults, &LogFaultProfile::loads_in_place,
	                        &LogFaultProfile::libc_calls, &LogFaultProfile::libc_kb, &LogFaultProfile::agc_calls,
	                        &LogFaultProfile::agc_kb, &LogFaultProfile::closed_parts, &LogFaultProfile::gpu_parts,
	                        &LogFaultProfile::opened_pages, &LogFaultProfile::invalidated,
	                        &LogFaultProfile::readback_loads, &LogFaultProfile::readback_stores,
	                        &LogFaultProfile::bda_syncs, &LogFaultProfile::late_asked, &LogFaultProfile::late_made,
	                        &LogFaultProfile::gpu_ranges, &LogFaultProfile::draws, &LogFaultProfile::dispatches}) {
		const double middle = (first.*field + second.*field) / 2.0;
		EXPECT_NEAR(built_in.*field, middle, middle * 0.01 + 0.06);
	}
	for (size_t i = 0; i < LogFaultProfile::SITES; ++i) {
		EXPECT_NEAR(built_in.site_shares[i], (first.site_shares[i] + second.site_shares[i]) / 2.0, 0.006);
	}
}

// ---------------------------------------------------------------------------------------------------------
// With the real renderer

class GpuV2VmemGpu: public testing::Test {
protected:
	bool Start(GpuV2Config config = {}) {
		config.enable_validation = true;
		memory                   = std::make_unique<OsGuestMemory>(config);
		backend                  = std::make_unique<GpuV2Backend>();
		client                   = std::make_unique<BackendFaultClient>(*backend);
		std::string err;
		if (!backend->Initialize(config, *memory, &err)) {
			return false; // The tests of the renderer itself say why.
		}
		EXPECT_TRUE(memory->Initialize(*client, &err)) << err;
		EXPECT_TRUE(memory->MapRegion(BASE, PAGES * PAGE));
		at = memory->GuestPtr(BASE);
		backend->BeginFrame(0);
		return true;
	}
	void TearDown() override {
		if (at != nullptr) {
			backend->EndFrame();
			backend->WaitIdle();
			EXPECT_EQ(backend->FailedOps(), 0u);
			EXPECT_EQ(backend->ValidationErrors(), 0u);
		}
		if (backend != nullptr) {
			backend->Shutdown();
		}
	}
	bool Write(uint64_t offset, uint32_t value, bool publish = false) {
		DispatchDesc desc;
		desc.pass_id      = 1;
		desc.buffer_count = 1;
		desc.buffers[0]   = {.guest_address = BASE + offset, .size = 4, .binding = 0, .writable = true};
		if (publish) {
			desc.scalar_publish_addr  = BASE + offset;
			desc.scalar_publish_width = 4;
		}
		SetConstants(desc, ComputeConstants {.value = value});
		const bool ok = backend->SubmitDispatch(desc);
		memory->FinishCloses(); // As before the signal that the guest waits for.
		return ok;
	}
	// Fills the linear image at `image` with the word at `color`.
	bool Draw(uint64_t image, uint64_t color) {
		DrawDesc desc;
		desc.pass_id      = 2;
		desc.vertex_count = 3;
		desc.buffer_count = 1;
		desc.buffers[0]   = {.guest_address = BASE + color, .size = 4, .binding = 0};
		desc.image_count  = 1;
		desc.images[0]    = {.image_id = 50 + image, .guest_address = BASE + image, .writable = true};
		SetConstants(desc, DrawConstants {});
		return backend->SubmitDraw(desc);
	}
	void Arm(uint64_t image) {
		backend->ArmLazyLinearImage(50 + image, {BASE + image, VkExecutor::IMAGE_BYTES});
		memory->FinishCloses();
	}

	static constexpr uint64_t           PAGES = 64;
	std::unique_ptr<OsGuestMemory>      memory; // Goes last, as the others use it.
	std::unique_ptr<GpuV2Backend>       backend;
	std::unique_ptr<BackendFaultClient> client;
	uint8_t*                            at = nullptr;
};

#define START_VMEM_OR_SKIP(...)                                                                               \
	if (!Start(__VA_ARGS__)) {                                                                                \
		GTEST_SKIP() << "no usable Vulkan device";                                                            \
	}

TEST_F(GpuV2VmemGpu, MixedPagesStayClosedAndRight) {
	START_VMEM_OR_SKIP();
	Store32(at + 0x800, 11);
	ASSERT_TRUE(Write(0x40, 1000));
	const auto demands = backend->GetStats().readback_demand_count;
	EXPECT_EQ(Load32(at + 0x800), 11u);
	Store32(at + 0x804, 12);
	at[0x809] = 0x7F; // Not a whole word.
	EXPECT_EQ(Load32(at + 0x804), 12u);
	auto stats = memory->GetStats();
	EXPECT_EQ(stats.loads_in_place, 2u);
	EXPECT_EQ(stats.stores_in_place, 2u);
	EXPECT_EQ(backend->GetStats().readback_demand_count, demands); // Nobody waited for the GPU.
	EXPECT_FALSE(memory->Allows(BASE, PAGE, false));
	uint32_t raw = 0;
	EXPECT_TRUE(memory->Read(BASE + 0x40, &raw, 4));
	EXPECT_EQ(raw, 0u); // What a page opened too early would show.

	EXPECT_EQ(Load32(at + 0x40), 1000u);
	EXPECT_EQ(Load32(at + 0x808), 0x7F00u);
	// Over the GPU's own word, and then the GPU again.
	ASSERT_TRUE(Write(0x40, 1001));
	Store32(at + 0x40, 5);
	EXPECT_EQ(Load32(at + 0x40), 5u);
	ASSERT_TRUE(Write(0x40, 1002));
	EXPECT_EQ(Load32(at + 0x40), 1002u);
}

TEST_F(GpuV2VmemGpu, TheCardSeesStoresInPlaceAndFastWrites) {
	START_VMEM_OR_SKIP();
	constexpr uint64_t IMAGE = 16 * PAGE;
	for (uint32_t round = 0; round < 4; ++round) {
		ASSERT_TRUE(Write(0x40, round)); // So that the page is closed.
		const uint32_t color = 0xFF000000u + round * 7919 + 1;
		Store32(at + 0x800, color);
		ASSERT_TRUE(Draw(IMAGE, 0x800));
		Arm(IMAGE);
		EXPECT_EQ(Load32(at + IMAGE + round * 100 * 4), color);
		const uint32_t other = color + 3;
		memory->FastMemcpy(at + 0x800, &other, 4);
		ASSERT_TRUE(Draw(IMAGE, 0x800));
		Arm(IMAGE);
		EXPECT_EQ(Load32(at + IMAGE + round * 100 * 4), other);
	}
	EXPECT_EQ(memory->GetStats().stores_in_place, 4u);
	EXPECT_EQ(memory->GetStats().fast_writes_gpu, 4u);
}

TEST_F(GpuV2VmemGpu, CountersComeFromTheRingByARealLoad) {
	START_VMEM_OR_SKIP();
	for (uint32_t i = 1; i <= 20; ++i) {
		ASSERT_TRUE(Write(0x40, i * 10, true));
		ASSERT_TRUE(Write(0x80, i, false)); // Beside it.
		EXPECT_EQ(Load32(at + 0x40), i * 10);
	}
	EXPECT_EQ(backend->GetStats().readback_scalar_ring_hits, 20u);
	EXPECT_EQ(backend->GetStats().readback_demand_count, 0u);
	EXPECT_EQ(memory->GetStats().loads_in_place, 20u);
}

// An addition needs the old bytes, so the renderer must not take them for overwritten.
TEST_F(GpuV2VmemGpu, AdditionsInMemoryStartFromTheGpusValue) {
	for (const bool in_place: {true, false}) {
		SCOPED_TRACE(in_place);
		if (!in_place) {
			TearDown();
		}
		GpuV2Config config;
		config.vmem_store_in_place = in_place;
		START_VMEM_OR_SKIP(config);
		ASSERT_TRUE(Write(0x40, 0x01020304));
		__asm__ volatile("addl $1, %0" : "+m"(*reinterpret_cast<uint32_t*>(at + 0x40)) : : "cc");
		EXPECT_EQ(Load32(at + 0x40), 0x01020305u);
		ASSERT_TRUE(Write(0x40, 0x11223344));
		__asm__ volatile("lock incl %0" : "+m"(*reinterpret_cast<uint32_t*>(at + 0x40)) : : "cc");
		EXPECT_EQ(Load32(at + 0x40), 0x11223345u);
	}
}

// The GPU writes to the page after the fault looked at it, and before it opens.
class LateWriter final: public IFaultClient {
public:
	explicit LateWriter(IFaultClient& client): m_client(client) {}

	bool Load(uint64_t vaddr, void* dst, uint32_t size) override { return m_client.Load(vaddr, dst, size); }
	bool Store(uint64_t vaddr, const void* src, uint64_t size) override { return m_client.Store(vaddr, src, size); }
	void OpenForStore(GuestRange range) override {
		if (const auto write = std::exchange(before_opening, {})) {
			write();
		}
		m_client.OpenForStore(range);
	}
	bool OpenHotPage(GuestRange written) override { return m_client.OpenHotPage(written); }

	std::function<void()> before_opening;

private:
	IFaultClient& m_client;
};

TEST_F(GpuV2VmemGpu, AdditionsSeeAWriteThatComesDuringTheirFault) {
	START_VMEM_OR_SKIP();
	LateWriter  late(*client);
	std::string err;
	memory->Shutdown();
	ASSERT_TRUE(memory->Initialize(late, &err)) << err;
	const auto close_for_stores = [&] {
		ASSERT_TRUE(backend->SubmitUpload({.range = {BASE, PAGE}}));
		(void)backend->GetStats(); // Waits for the recording.
		ASSERT_TRUE(memory->Allows(BASE, PAGE, false));
		ASSERT_FALSE(memory->Allows(BASE, PAGE, true));
	};
	auto* const word    = reinterpret_cast<uint32_t*>(at + 0x40);
	const auto  written = [&](uint32_t value) {
        late.before_opening = [this, value] { EXPECT_TRUE(Write(0x40, value)); };
	};
	Store32(at + 0x40, 7);
	close_for_stores();
	written(0x11223344);
	__asm__ volatile("lock incl %0" : "+m"(*word) : : "cc");
	EXPECT_EQ(Load32(at + 0x40), 0x11223345u);
	close_for_stores();
	written(0x55667788);
	__asm__ volatile("addl $0x10, %0" : "+m"(*word) : : "cc");
	EXPECT_EQ(Load32(at + 0x40), 0x55667798u);
	close_for_stores();
	written(0x01020304);
	__asm__ volatile("lock addl $1, %0" : "+m"(*word) : : "cc");
	EXPECT_EQ(Load32(at + 0x40), 0x01020305u);
	EXPECT_FALSE(late.before_opening); // All three came to it.
	memory->Shutdown();
	ASSERT_TRUE(memory->Initialize(*client, &err)) << err;
}

// Single bytes in an image that only the card has: the rest of their texels must not get lost.
TEST_F(GpuV2VmemGpu, BytesStoredInAnImageOfTheCardLeaveItsTexelsWhole) {
	START_VMEM_OR_SKIP();
	constexpr uint64_t IMAGE = 16 * PAGE + 0x400;
	Store32(at + 8 * PAGE, 0xFF112233u);
	ASSERT_TRUE(Draw(IMAGE, 8 * PAGE));
	Arm(IMAGE);
	*reinterpret_cast<volatile uint8_t*>(at + IMAGE + 1)  = 0xAA;
	*reinterpret_cast<volatile uint16_t*>(at + IMAGE + 3) = 0xBBCC; // Over two texels.
	memory->FastMemset(at + IMAGE + 0x2001, 0xEE, 2);
	DrawDesc sample;
	sample.pass_id      = 3;
	sample.vertex_count = 3;
	sample.image_count  = 1;
	sample.images[0]    = {.image_id = 50 + IMAGE, .guest_address = BASE + IMAGE, .binding = 1};
	SetConstants(sample, DrawConstants {});
	ASSERT_TRUE(backend->SubmitDraw(sample)); // Takes the stores to the card.
	Arm(IMAGE);
	EXPECT_EQ(Load32(at + IMAGE), 0xCC11AA33u);
	EXPECT_EQ(Load32(at + IMAGE + 4), 0xFF1122BBu);
	EXPECT_EQ(Load32(at + IMAGE + 8), 0xFF112233u);
	EXPECT_EQ(Load32(at + IMAGE + 0x2000), 0xFFEEEE33u);
}

// Once the guest has replaced all that the GPU wrote, its loads need no fault any more.
TEST_F(GpuV2VmemGpu, OverwritingTheLastGpuBytesLetsLoadsThrough) {
	START_VMEM_OR_SKIP();
	ASSERT_TRUE(Write(0x40, 5));
	ASSERT_TRUE(Write(0x80, 6));
	Store32(at + 0x40, 7);
	EXPECT_FALSE(memory->Allows(BASE, PAGE, false));
	Store32(at + 0x80, 8);
	EXPECT_TRUE(memory->Allows(BASE, PAGE, false));
	EXPECT_FALSE(memory->Allows(BASE, PAGE, true));
	EXPECT_EQ(Load32(at + 0x40), 7u);
	EXPECT_EQ(Load32(at + 0x80), 8u);
	EXPECT_EQ(memory->GetStats().hw_read_faults, 0u);
}

// Review-2 point A with a real image: the guest's memory has its old texels, and the card has drawn new ones.
TEST_F(GpuV2VmemGpu, AHotPageLeavesTheImageBesideItAlone) {
	START_VMEM_OR_SKIP();
	constexpr uint64_t IMAGE = 16 * PAGE + 0x400; // Begins inside a page.
	const std::array<uint32_t, 2> colors {0xFF112233u, 0xFF445566u};
	std::memcpy(at + 8 * PAGE, colors.data(), 8);
	ASSERT_TRUE(Draw(IMAGE, 8 * PAGE));
	Arm(IMAGE);
	EXPECT_EQ(Load32(at + IMAGE), colors[0]); // Its pages are open for loads from here on.
	ASSERT_TRUE(Draw(IMAGE, 8 * PAGE + 4));   // Not armed yet, so only the card knows.
	for (uint32_t i = 0; i < 3 * OsGuestMemory::OPEN_AFTER; ++i) {
		memory->FastMemcpy(at + 16 * PAGE + 0x100, &i, 4);
	}
	EXPECT_EQ(Load32(at + 16 * PAGE + 0x100), 3 * OsGuestMemory::OPEN_AFTER - 1);
	EXPECT_EQ(memory->GetStats().fast_writes_hot_opens, 0u);
	// Samples it, which would upload what counts as new in guest memory.
	DrawDesc sample;
	sample.pass_id      = 3;
	sample.vertex_count = 3;
	sample.image_count  = 1;
	sample.images[0]    = {.image_id = 50 + IMAGE, .guest_address = BASE + IMAGE, .binding = 1};
	SetConstants(sample, DrawConstants {});
	ASSERT_TRUE(backend->SubmitDraw(sample));
	Arm(IMAGE);
	std::vector<uint32_t> texels(VkExecutor::IMAGE_BYTES / 4);
	std::memcpy(texels.data(), at + IMAGE, VkExecutor::IMAGE_BYTES);
	EXPECT_EQ(std::ranges::count(texels, colors[1]), static_cast<std::ptrdiff_t>(texels.size()));

	// A page without an image does open, and closes with the next use.
	ASSERT_TRUE(backend->SubmitUpload({.range = {BASE + 2 * PAGE, PAGE}}));
	(void)backend->GetStats(); // Waits for the recording.
	EXPECT_FALSE(memory->Allows(BASE + 2 * PAGE, PAGE, true));
	for (uint32_t i = 0; i < OsGuestMemory::OPEN_AFTER; ++i) {
		memory->FastMemcpy(at + 2 * PAGE + i * 4, &colors[0], 4);
	}
	EXPECT_EQ(memory->GetStats().fast_writes_hot_opens, 1u);
	EXPECT_TRUE(memory->Allows(BASE + 2 * PAGE, PAGE, true));
	const uint64_t faults = memory->GetStats().hw_write_faults;
	Store32(at + 2 * PAGE + 0x900, colors[1]);
	EXPECT_EQ(memory->GetStats().hw_write_faults, faults);
	ASSERT_TRUE(Draw(32 * PAGE, 2 * PAGE + 0x900));
	Arm(32 * PAGE);
	EXPECT_EQ(Load32(at + 32 * PAGE + 64), colors[1]);
}

TEST_F(GpuV2VmemGpu, UnmappingWithWorkInFlight) {
	START_VMEM_OR_SKIP();
	constexpr uint64_t OTHER = BASE + PAGES * PAGE;
	for (uint32_t i = 0; i < 6; ++i) {
		ASSERT_TRUE(memory->MapRegion(OTHER, 4 * PAGE));
		uint8_t* const other = memory->GuestPtr(OTHER);
		EXPECT_EQ(Load32(other + 0x40), 0u);
		ASSERT_TRUE(Write(PAGES * PAGE + 0x40, i + 1, true));
		if (i % 2 == 0) {
			EXPECT_EQ(Load32(other + 0x40), i + 1);
		}
		ASSERT_TRUE(Write(PAGES * PAGE + 0x40, i + 100, true));
		backend->NotifyUnmap({OTHER, 4 * PAGE});
		ASSERT_TRUE(memory->UnmapRegion(OTHER));
	}
}

// Threads of the guest that fault and copy beside one that gives the card work.
TEST_F(GpuV2VmemGpu, ThreadsShareMixedPages) {
	START_VMEM_OR_SKIP();
	constexpr uint32_t    SHARED = 24;
	constexpr uint32_t    ROUNDS = 400;
	std::atomic<uint32_t> wrong {0};
	std::atomic<bool>     stop {false};
	// Each has 512 bytes of every page to itself.
	const auto work = [&](uint32_t thread) {
		std::mt19937         random(thread);
		std::vector<uint8_t> want(SHARED * 512);
		while (!stop) {
			const uint32_t page = random() % SHARED;
			const uint32_t size = 1 + random() % 200;
			const uint32_t from = random() % (512 - size);
			uint8_t* const to   = at + page * PAGE + 0x800 + thread * 512;
			uint8_t* const mine = want.data() + page * 512;
			const auto     data = Pattern(size, random());
			switch (random() % 4) {
				case 0:
					memory->FastMemcpy(to + from, data.data(), size);
					std::memcpy(mine + from, data.data(), size);
					break;
				case 1:
					Store32(to + from / 4 * 4, size);
					std::memcpy(mine + from / 4 * 4, &size, 4);
					break;
				case 2:
					memory->FastMemmove(to + from, to + 200, size);
					std::memmove(mine + from, mine + 200, size);
					break;
				default: {
					uint32_t value = 0;
					std::memcpy(&value, mine + from / 4 * 4, 4);
					wrong += Load32(to + from / 4 * 4) == value ? 0 : 1;
					break;
				}
			}
		}
		for (uint32_t page = 0; page < SHARED; ++page) {
			std::array<uint8_t, 512> got {};
			std::memcpy(got.data(), at + page * PAGE + 0x800 + thread * 512, 512);
			wrong += std::memcmp(got.data(), want.data() + page * 512, 512) == 0 ? 0 : 1;
		}
	};
	std::thread first(work, 0);
	std::thread second(work, 1);
	for (uint32_t round = 0; round < ROUNDS; ++round) {
		if (round % 20 == 19) {
			backend->EndFrame();
			backend->BeginFrame(round);
		}
		for (uint32_t i = 0; i < 6; ++i) {
			wrong += Write((round * 5 + i) % SHARED * PAGE + 0x40, round * 10 + i, i % 2 == 0) ? 0 : 1;
		}
		const uint32_t i = round % 6;
		wrong += Load32(at + (round * 5 + i) % SHARED * PAGE + 0x40) == round * 10 + i ? 0 : 1;
	}
	stop = true;
	first.join();
	second.join();
	EXPECT_EQ(wrong, 0u);
	EXPECT_GT(memory->GetStats().stores_in_place, 0u);
	EXPECT_GT(memory->GetStats().loads_in_place, 0u);
}

TEST_F(GpuV2VmemGpu, WorkOfTheLogIsRightInBothModes) {
	// A tenth of a frame of the log, which is enough to meet everything in it.
	auto log = LogFaultProfile::Default();
	for (const auto field: {&LogFaultProfile::write_faults, &LogFaultProfile::stores_in_place,
	                        &LogFaultProfile::read_faults, &LogFaultProfile::loads_in_place,
	                        &LogFaultProfile::libc_calls, &LogFaultProfile::libc_kb, &LogFaultProfile::agc_calls,
	                        &LogFaultProfile::agc_kb, &LogFaultProfile::gpu_parts, &LogFaultProfile::opened_pages,
	                        &LogFaultProfile::gpu_ranges, &LogFaultProfile::draws, &LogFaultProfile::dispatches}) {
		log.*field /= 10.0;
	}
	for (const bool on: {false, true}) {
		SCOPED_TRACE(on);
		if (on) {
			TearDown();
		}
		GpuV2Config config;
		config.vmem_late_closes = config.vmem_load_in_place = config.vmem_store_in_place = config.vmem_fast_writes = on;
		config.scalar_publish_ring = on;
		START_VMEM_OR_SKIP(config);
		backend->EndFrame();
		FaultWorkload work(log, *memory, *backend);
		ASSERT_TRUE(work.Map());
		for (uint32_t frame = 0; frame < 6; ++frame) {
			work.Frame(frame);
		}
		work.Verify();
		const auto& result = work.GetResult();
		EXPECT_EQ(result.untaken, 0u);
		EXPECT_EQ(result.stale, 0u);
		EXPECT_EQ(result.leaks, 0u);
		EXPECT_EQ(result.corrupt, 0u);
		const auto stats = memory->GetStats();
		EXPECT_GT(stats.hw_write_faults, 0u);
		EXPECT_GT(stats.hw_read_faults, 0u);
		EXPECT_EQ(stats.stores_in_place != 0, on);
		EXPECT_EQ(stats.loads_in_place != 0, on);
		EXPECT_EQ(stats.fast_writes_ops != 0, on);
		EXPECT_EQ(stats.fast_writes_hot_opens != 0, on);
		EXPECT_EQ(stats.late_close_asked != 0, on);
		EXPECT_EQ(backend->GetStats().readback_scalar_ring_hits != 0, on);
		backend->BeginFrame(100); // For TearDown().
	}
}

} // namespace Kyty::GpuV2::VmemTests

#endif
