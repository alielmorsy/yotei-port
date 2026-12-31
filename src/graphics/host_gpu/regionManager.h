#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_

#include "common/assert.h"
#include "common/longFrames.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/perfDiag.h"

#include <array>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#undef MemoryBarrier
#elif defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

// What a TrackingSpinLock is held for, for statistics.
enum class LockUse : uint8_t { Other, Store, Open, CloseAhead, Upload, FindImage, LoadImage, Collect, Statistics, Count };
inline constexpr std::array<const char*, static_cast<size_t>(LockUse::Count)> LockUseNames {
    "other", "a store", "opening pages", "closing ahead", "closing pages for an upload", "finding an image",
    "using or loading an image", "the collector", "the log's statistics"};
enum class LockKind : uint8_t { Tracker, Textures, Count };
// Which work of the guest's thread takes the lock, for statistics.
enum class LockCall : uint8_t { Other, FastStore, StoreInPlace, WriteFault, Readback, HostWrite, Count };
inline thread_local LockCall t_lock_call = LockCall::Other;
class LockCallScope final {
public:
	explicit LockCallScope(LockCall call) noexcept: m_outer(std::exchange(t_lock_call, call)) {}
	~LockCallScope() { t_lock_call = m_outer; }
	KYTY_CLASS_NO_COPY(LockCallScope);

private:
	LockCall m_outer;
};

// The GPU thread's waits for a TrackingSpinLock beyond a short hold.
struct LongLockWaits {
	struct Sum {
		PerfDiag::Counter waits {0}, ns {0}, longest_ns {0};
	};
	std::array<Sum, static_cast<size_t>(LockUse::Count)> by_use;
	PerfDiag::Counter                                    lent {0}; // Waits that lent their priority.
};
inline LongLockWaits g_long_lock_waits;

// All waits of the thread that ends the game's frames, also short ones.
struct GameLockWaits {
	struct Sum {
		PerfDiag::Counter waits {0}, ns {0}, longest_ns {0}, long_ns {0}; // Long: above ShortHold.
	};
	using ByUse    = std::array<Sum, static_cast<size_t>(LockUse::Count)>;
	using ByHolder = std::array<ByUse, 2>; // Another thread of the game or a helper, the GPU thread.
	std::array<std::array<ByHolder, static_cast<size_t>(LockCall::Count)>, static_cast<size_t>(LockKind::Count)> sums;
	std::atomic<uint32_t> gpu_thread {0};
	// Of all threads: what needed no lock.
	PerfDiag::Counter stores_unlocked {0}, images_unlocked {0}, tables_unlocked {0};
};
inline GameLockWaits g_game_lock_waits;

// Raises one thread at a time to the priority of the calling one, until it ends or is given another. The
// game's threads spin on all cores, so one that loses its core with a lock held could be off it for
// milliseconds. Windows raises nobody for a lock that it does not know.
class LentPriority final {
public:
	LentPriority() = default;
	~LentPriority() { TakeBack(); }
	KYTY_CLASS_NO_COPY(LentPriority);

	// Whether the thread runs at a lent priority now. Not if its own is as high.
	bool LendTo(uint32_t thread) noexcept {
		if (thread != m_thread) {
			TakeBack();
			m_thread = thread;
			Lend();
		}
		return m_handle != nullptr;
	}

private:
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	void Lend() noexcept {
		const auto handle = m_thread == 0 ? nullptr
		                                  : OpenThread(THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION,
		                                               FALSE, m_thread);
		if (handle == nullptr) {
			return;
		}
		const int own = GetThreadPriority(GetCurrentThread());
		m_priority    = GetThreadPriority(handle);
		if (m_priority < own && GetProcessIdOfThread(handle) == GetCurrentProcessId() &&
		    SetThreadPriority(handle, own) != 0) {
			m_handle = handle;
		} else {
			CloseHandle(handle);
		}
	}
	void TakeBack() noexcept {
		if (m_handle != nullptr) {
			(void)SetThreadPriority(m_handle, m_priority);
			CloseHandle(m_handle);
			m_handle = nullptr;
		}
	}
	int   m_priority = 0;
#else
	void  Lend() noexcept {}
	void  TakeBack() noexcept {}
#endif
	void*    m_handle = nullptr;
	uint32_t m_thread = 0;
};

class TrackingSpinLock final {
public:
	explicit TrackingSpinLock(LockKind kind = LockKind::Tracker) noexcept: m_kind(kind) {}

	void lock() noexcept {
		const auto thread = CurrentThread();
		if (m_lock.test_and_set(std::memory_order_acquire)) [[unlikely]] {
			LockContended(thread);
		}
		m_owner.store(thread, std::memory_order_relaxed);
	}
	[[nodiscard]] bool try_lock() noexcept {
		if (m_lock.test(std::memory_order_relaxed) || m_lock.test_and_set(std::memory_order_acquire)) {
			return false;
		}
		m_owner.store(CurrentThread(), std::memory_order_relaxed);
		return true;
	}
	void unlock() noexcept {
		EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) != CurrentThread());
		m_owner.store(0, std::memory_order_relaxed);
		m_use.store(LockUse::Other, std::memory_order_relaxed);
		m_lock.clear(std::memory_order_release);
	}
	// The holder tells what it is about to do.
	void HoldFor(LockUse use) noexcept { m_use.store(use, std::memory_order_relaxed); }
	static uint32_t CurrentThread() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		return GetCurrentThreadId();
#elif defined(__APPLE__)
		// mach thread port is a nonzero per-thread id (0 is the "no owner" sentinel).
		static thread_local const uint32_t tid =
		    static_cast<uint32_t>(pthread_mach_thread_np(pthread_self()));
		return tid;
#elif defined(__linux__)
		static thread_local const uint32_t tid = static_cast<uint32_t>(::syscall(SYS_gettid));
		return tid;
#else
		EXIT("region tracking thread identity is unsupported on this platform\n");
#endif
	}

private:
	// Longer than nearly every hold, which is a protection call at most.
	static constexpr auto ShortHold = std::chrono::microseconds(20);

	void LockContended(uint32_t thread) noexcept {
		using Clock = std::chrono::steady_clock;
		std::optional<Common::LongFrames::Scope> waiting;
		if (PerfDiag::g_enabled) {
			waiting.emplace(Common::LongFrames::Part::TrackerLock);
			if (PerfDiag::t_counts_gpu_thread) {
				g_game_lock_waits.gpu_thread.store(thread, std::memory_order_relaxed);
			}
		}
		const bool game   = PerfDiag::g_enabled && Common::LongFrames::IsThread(Common::LongFrames::Who::Game);
		const auto holder = m_owner.load(std::memory_order_relaxed);
		auto       held   = LockUse::Other;
		const auto             start = Clock::now();
		auto                   next  = start + ShortHold;
		std::optional<LockUse> use; // Of the first holder that took long.
		bool                   lent = false;
		LentPriority           priority;
		do {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			// Wait on reads, so the holder's cache line is not written until the lock is free.
			for (uint32_t spins = 1; m_lock.test(std::memory_order_relaxed); ++spins) {
				if (held == LockUse::Other) { // It tells only after it has the lock.
					held = m_use.load(std::memory_order_relaxed);
				}
				if (spins % 64 == 0 && Clock::now() >= next) [[unlikely]] {
					if (!use) {
						use = m_use.load(std::memory_order_relaxed);
					}
					if (priority.LendTo(m_owner.load(std::memory_order_relaxed))) {
						lent = true;
					} else {
						std::this_thread::yield(); // The holder may need this core.
					}
					next = Clock::now() + ShortHold;
				}
#if defined(__x86_64__) || defined(_M_X64)
				_mm_pause();
#elif defined(_M_ARM64)
				__yield();
#elif defined(__aarch64__)
				asm volatile("yield");
#endif
			}
		} while (m_lock.test_and_set(std::memory_order_acquire));
		if (use && PerfDiag::t_counts_gpu_thread) [[unlikely]] {
			auto&          sum = g_long_lock_waits.by_use[static_cast<size_t>(*use)];
			const uint64_t ns  = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
			sum.waits.fetch_add(1, std::memory_order_relaxed);
			sum.ns.fetch_add(ns, std::memory_order_relaxed);
			sum.longest_ns.Raise(ns);
			g_long_lock_waits.lent.fetch_add(lent ? 1u : 0u, std::memory_order_relaxed);
		}
		if (game) [[unlikely]] {
			const auto     by_gpu = holder != 0 && holder == g_game_lock_waits.gpu_thread.load(std::memory_order_relaxed);
			auto&          sum    = g_game_lock_waits.sums[static_cast<size_t>(m_kind)][static_cast<size_t>(t_lock_call)]
			                                      [by_gpu ? 1 : 0][static_cast<size_t>(held)];
			const uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
			sum.waits.fetch_add(1, std::memory_order_relaxed);
			sum.ns.fetch_add(ns, std::memory_order_relaxed);
			sum.long_ns.fetch_add(use ? ns : 0u, std::memory_order_relaxed);
			sum.longest_ns.Raise(ns);
		}
	}

	std::atomic_flag     m_lock = ATOMIC_FLAG_INIT;
	std::atomic_uint32_t m_owner {0};
	std::atomic<LockUse> m_use {LockUse::Other};
	const LockKind       m_kind;
};

static_assert(std::atomic_uint32_t::is_always_lock_free);

class RegionManager final {
public:
	RegionManager(PageManager& page_manager, uint64_t cpu_addr)
	    : m_page_manager(page_manager), m_cpu_addr(cpu_addr) {
		m_cpu_dirty.Fill();
	}

	KYTY_CLASS_NO_COPY(RegionManager);

	template <DirtySource source>
	[[nodiscard]] bool IsModified(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return GetBits<source>().Any(start, end);
	}
	[[nodiscard]] bool IsGpuModifiedThroughout(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return m_gpu_dirty.All(start, end);
	}

	// noted(watched) runs once the state is changed and before the protection is: whether that
	// changes for one of the pages, which with source Cpu means that the region watched it.
	// opening: pages that get CPU-dirty stay closed until the caller has given the lock back and finishes it.
	template <DirtySource source, bool enable, typename Noted = void (*)(bool)>
	void ChangeState(uint64_t offset, uint64_t size, Noted&& noted = [](bool) {},
	                 PageManager::Opening* opening = nullptr) {
		const auto [start, end] = GetPageRange(offset, size);
		if constexpr (source == DirtySource::Cpu && enable) {
			if (m_gpu_dirty.Any(start, end)) {
				EXIT("CPU dirty state conflicts with GPU dirty state\n");
			}
		}
		auto&      bits = GetBits<source>();
		RegionBits changed = enable ? RegionBits(~bits, start, end) : RegionBits(bits, start, end);
		if constexpr (source == DirtySource::Cpu) {
			// A closed dirty page is watched already: it opens when enabled, and stays so if not.
			const RegionBits closed(m_closed, start, end);
			if constexpr (enable) {
				changed.SetBits(closed);
			} else {
				changed.UnsetBits(closed);
			}
			m_closed.UnsetRange(start, end);
			m_noted.UnsetRange(start, end);
		}
		if constexpr (enable) {
			bits.SetRange(start, end);
		} else {
			bits.UnsetRange(start, end);
			if constexpr (source == DirtySource::Cpu) {
				WaitForStores();
			}
		}
		noted(!changed.None());
		if constexpr (source == DirtySource::Cpu) {
			if (enable && opening != nullptr) {
				if (!changed.None()) {
					m_page_manager.BeginOpening(m_cpu_addr, changed, *opening);
				}
				return;
			}
			UpdateProtection<!enable, false>(changed);
		} else {
			UpdateProtection<enable, true>(changed);
		}
	}

	template <DirtySource source, bool clear, typename Func>
	void ForEachModifiedRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      bits         = GetBits<source>();
		if (!bits.Any(start, end)) {
			return;
		}
		RegionBits mask(bits, start, end);
		if constexpr (clear) {
			bits.UnsetRange(start, end);
			if constexpr (source == DirtySource::Cpu) {
				RegionBits open(mask, start, end);
				open.UnsetBits(m_closed);
				m_closed.UnsetRange(start, end);
				m_noted.UnsetRange(start, end);
				// Before the bytes are read. Always: the page may have been opened since a store to it began.
				WaitForStores();
				UpdateProtection<true, false>(open);
			} else {
				UpdateProtection<false, true>(mask);
			}
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	// Write-watches the CPU-dirty pages of the range ahead of their upload, which then finds them
	// closed. They stay dirty, and a store opens them again.
	void CloseDirty(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		if (!m_cpu_dirty.Any(start, end)) {
			return;
		}
		RegionBits open(m_cpu_dirty, start, end);
		open.UnsetBits(m_closed);
		m_closed.SetBits(open);
		UpdateProtection<true, false>(open);
	}

	// The range was written past its protection. Its clean pages become dirty and stay closed.
	// Returns whether any page transitioned clean -> dirty or was not already in m_closed.
	[[nodiscard]] bool MarkStored(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		const RegionBits clean(~m_cpu_dirty, start, end);
		const bool       all_closed = m_closed.All(start, end);
		m_closed.SetBits(clean);
		m_cpu_dirty.SetRange(start, end);
		return !clean.None() || !all_closed;
	}

	// With the lock, once whoever uploads the range knows of its dirty pages: later stores past the
	// protection of those that are closed need no lock.
	void NoteStored(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		if (m_closed.All(start, end)) [[likely]] {
			m_noted.SetRange(start, end);
		}
	}
	// Without the lock: whether the range is noted. Then no upload reads its bytes until EndStore, and the
	// caller stores right away, once. An upload takes the bits away and then waits for those that are at it.
	// Either it sees the count or BeginStore sees the bits gone. GPU writes to a dirty page, and so readbacks
	// over it, upload it first.
	[[nodiscard]] bool BeginStore(uint64_t offset, uint64_t size) noexcept {
		const auto [start, end] = GetPageRange(offset, size);
		if (!m_noted.All(start, end)) {
			return false;
		}
		const auto storing = m_storing.fetch_add(1);
		std::atomic_thread_fence(std::memory_order_seq_cst);
		if (storing == 0) { // Later ones may be off again, or refused, while the first is off its core.
			m_storer.store(TrackingSpinLock::CurrentThread(), std::memory_order_relaxed);
		}
		if ((storing & UploadWaits) != 0 || !m_noted.All(start, end)) [[unlikely]] {
			EndStore();
			return false;
		}
		return true;
	}
	void EndStore() noexcept { m_storing.fetch_sub(1); }

	[[nodiscard]] uint64_t Address() const noexcept { return m_cpu_addr; }

	void FetchCpuBits(uint64_t offset) const noexcept {
#if defined(__x86_64__) || defined(_M_X64)
		if (offset < TRACKER_REGION_SIZE) {
			_mm_prefetch(static_cast<const char*>(m_cpu_dirty.WordAddress(offset / TRACKER_PAGE_SIZE)),
			             _MM_HINT_T0);
		}
#else
		(void)offset;
#endif
	}

	TrackingSpinLock lock;

private:
	// With the lock, once no bit of m_noted is left for the pages in question.
	void WaitForStores() noexcept {
		std::atomic_thread_fence(std::memory_order_seq_cst);
		if (m_storing.load() == 0) [[likely]] {
			return;
		}
		using Clock = std::chrono::steady_clock;
		// A store takes a fraction of a microsecond, unless its thread is off its core.
		constexpr auto Short = std::chrono::microseconds(20);
		auto           next  = Clock::now() + Short;
		LentPriority   priority;
		// Stores to other pages of the region must not keep coming.
		m_storing.fetch_or(UploadWaits);
		for (uint32_t spins = 1; m_storing.load() != UploadWaits; ++spins) {
			if (spins % 64 == 0 && Clock::now() >= next) [[unlikely]] {
				if (!priority.LendTo(m_storer.load(std::memory_order_relaxed))) {
					std::this_thread::yield();
				}
				next = Clock::now() + Short;
			}
#if defined(__x86_64__) || defined(_M_X64)
			_mm_pause();
#endif
		}
		m_storing.fetch_and(~UploadWaits);
	}

	// CPU-dirty pages are not write-watched, except those in m_closed; GPU-dirty pages are
	// read-watched.
	template <bool track, bool is_read>
	void UpdateProtection(RegionBits& changed) {
		if (!changed.None()) {
			m_page_manager.UpdatePageWatchersForRegion<track, is_read>(m_cpu_addr, changed);
		}
	}

	template <DirtySource source>
	RegionBits& GetBits() {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	template <DirtySource source>
	const RegionBits& GetBits() const {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	[[nodiscard]] static std::pair<size_t, size_t> GetPageRange(uint64_t offset, uint64_t size) {
		return {static_cast<size_t>(offset / TRACKER_PAGE_SIZE),
		        static_cast<size_t>((offset + size + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE)};
	}

	PageManager& m_page_manager;
	uint64_t     m_cpu_addr = 0;
	RegionBits   m_cpu_dirty;
	RegionBits   m_closed; // CPU-dirty and write-watched.
	RegionBits   m_noted;  // Of those, the ones that NoteStored was called for.
	static constexpr uint32_t UploadWaits = 1u << 31u;
	std::atomic<uint32_t> m_storing {0}; // Stores without the lock, of any noted page, and that bit.
	std::atomic<uint32_t> m_storer {0};  // The thread of the last one that began alone.
	RegionBits   m_gpu_dirty;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
