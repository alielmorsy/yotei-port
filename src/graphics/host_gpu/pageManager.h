#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_

#include "common/common.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace Libs::Graphics {

// KYTY_LATE_STORE_CLOSES=1: the thread that copies a page for an upload also closes it to stores, right before
// the copy. 2: and compares the protection with the state. Not constant for the tests.
inline int g_late_store_closes = [] {
	const char* value = std::getenv("KYTY_LATE_STORE_CLOSES");
	return value == nullptr ? 0 : std::atoi(value);
}();

enum class PageFaultAccess { Read, Write, Execute };

#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
// For tests: mode 2 of the late closes, which the config cannot ask for. -1: as the config says.
void ForceLateCloseMode(int mode);
#endif

class PageManager final {
public:
	PageManager();
	// The owner must stop all PageManager callers before destruction.
	~PageManager();

	KYTY_CLASS_NO_COPY(PageManager);

	template <bool track, bool is_read = false>
	void UpdatePageWatchers(uint64_t vaddr, uint64_t size);
	template <bool track, bool is_read = false>
	void UpdatePageWatchersForRegion(uint64_t base_addr, RegionBits& mask);

	// Opening in two steps, so that others need not wait for the protection calls. BeginOpening takes one write
	// watcher from each page of the mask, as UpdatePageWatchersForRegion<false, false> does, and notes the pages
	// that nobody watches any more. FinishOpening opens those, without any lock of a page's trackers. Until then
	// stores to them still trap, and whatever changes their protection waits for them.
	struct Opening {
		void*      region    = nullptr; // Null: nothing to open.
		uint64_t   base_addr = 0;
		RegionBits pages;
	};
	void BeginOpening(uint64_t base_addr, const RegionBits& mask, Opening& opening);
	void FinishOpening(Opening& opening) noexcept;
	// Waits for the pages of the range that other threads have begun to open. The caller may hold no lock that
	// ProtectGuestHostMemory takes.
	void AwaitOpenings(uint64_t vaddr, uint64_t size) const noexcept;
	// Without a lock: whether some page of the range has such a mark. Who may pass over a busy region asks this
	// too, instead of waiting with the region's lock held.
	[[nodiscard]] bool IsOpening(uint64_t vaddr, uint64_t size) const noexcept;
	// gpuBackend.vmemOpenUnlocked.
	[[nodiscard]] static bool OpensUnlocked() noexcept;

	// The live watcher table (TRACKER_PAGE_STATE_SIZE), for code that asks without a lock whether a
	// read would trap. The count changes before the protection does, so a page can still trap.
	[[nodiscard]] const void* Watchers() const noexcept;
	// Maximum write-watcher count across the range, or 2+ capped at 2. Lock-free read.
	[[nodiscard]] uint8_t     MaxWriteWatchers(uint64_t vaddr, uint64_t size) const noexcept;

	// Any thread, without a lock. While a page's stamp is odd, stores to it trap and none of its
	// bytes are GPU-written; any change of the page also changes the stamp. So bytes read after an
	// odd stamp are still the same as long as the stamp is. It only covers stores at this address.
	[[nodiscard]] uint32_t Stamp(uint64_t vaddr) const noexcept;
	// The range was written past its protection, or may be writable whatever the watchers say.
	void NoteWrite(uint64_t vaddr, uint64_t size) const noexcept;
	void ForgetStamps(uint64_t vaddr, uint64_t size) const noexcept;
	// The protection calls the calling thread has made, for statistics.
	[[nodiscard]] static uint64_t OwnProtects() noexcept;

	// Late closing: a thread that called CloseLateHere leaves it to another one to take a page's read
	// access away after UpdatePageWatchersForRegion<true, true>. The watchers and stamps change at
	// once, only the host's protection does later, for neighbours together. Only pages already closed
	// to stores wait like this, so stores trap as before. Until then guest reads get the bytes from
	// before the GPU's writes. That is right as long as nothing told the guest of them, so FinishCloses
	// comes before anything the guest may take for a signal, and before their submission reaches the
	// GPU. A guest that polls the bytes themselves reads old ones a moment longer. All other read
	// watchers close their pages at once, also those that wait for it.
	//
	// KYTY_LATE_CLOSES=0 turns it off, 2 also checks the protections and counts what is wrong.
	// KYTY_CLOSE_UNLOCKED=0: whoever asks for a close waits for those being made in the same region.
	void StartLateCloses();
	// The calling thread, for this manager. Without StartLateCloses it changes nothing.
	void CloseLateHere(bool late) const noexcept;
	// Any thread: what FinishCloses takes to wait only for what was asked for up to now.
	[[nodiscard]] uint64_t Closes() const noexcept;
	// Any thread without the locks of a page's trackers: afterwards those closes are made.
	void                   FinishCloses(uint64_t closes = UINT64_MAX) noexcept;
	// Whether a page of the range still has to be closed.
	[[nodiscard]] bool     AwaitsClose(uint64_t vaddr, uint64_t size) const noexcept;
	// For the check: the calling thread, one that closes late, is about to signal the guest.
	void                   NoteSignal() noexcept;
	void                   PrintLateCloses(std::FILE* out, uint64_t frames);

	// Closing for an upload in two steps. While a thread is in such a scope, UpdatePageWatchersForRegion<true, false>
	// adds the write watchers and leaves the protection calls to FinishStoreCloses. Whoever copies the bytes calls
	// that first, so a store before the close is in the copy, and one after it traps. In between the page counts as
	// open: its stamp stays even. Whoever else changes or adds a watcher of such a page closes it first, or, if it
	// opens the page, takes the mark away. The bytes of each page that was left have to be copied by somebody.
	class LateStoreScope {
	public:
		LateStoreScope(const PageManager& pages, bool late) noexcept;
		~LateStoreScope();
		KYTY_CLASS_NO_COPY(LateStoreScope);

	private:
		const PageManager* m_last;
	};
	// Any thread without the locks of this class: afterwards every page of the range that was left is closed. It
	// closes those of the whole region, as the others are copied next.
	void               FinishStoreCloses(uint64_t vaddr, uint64_t size) noexcept;
	// Whether any page may still have to be closed to stores.
	[[nodiscard]] bool AwaitsStoreCloses() const noexcept;

	struct LateCloseCounts {
		uint64_t asked = 0, made = 0, made_by_thread = 0, waits = 0, wrong = 0;
		uint64_t passed = 0; // Asked for while a call for the same region was made.
		// Pages left to FinishStoreCloses, its calls, those of them on a thread that closes late (the GPU thread)
		// and what they took there, with the wait for the region.
		uint64_t stores = 0, store_calls = 0, store_calls_here = 0, store_ns_here = 0;
	};
	// Since the last call; wrong since the start.
	[[nodiscard]] LateCloseCounts TakeLateCloseCounts() noexcept;
	// Tests: while it is set, only FinishCloses closes pages.
	void                          HoldLateCloses(bool hold) noexcept;
	// Tests: while it is set, late closes stop before their protection call; the other waits for that.
	void                          HoldCloseCall(bool hold) noexcept;
	void                          AwaitHeldCall() const noexcept;

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_PAGEMANAGER_H_
