#pragma once

#include <array>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <utility>
#include <vector>

namespace Kyty::GpuV2
{
    struct ProtectStats
    {
        uint64_t virtual_protect_calls = 0;
        uint64_t pages_protected = 0; // With those that a call only passed over.
        uint64_t late_close_asked = 0;
        uint64_t late_close_made = 0; // Calls.
        uint64_t late_close_waits = 0; // FinishCloses() had to wait for another thread.
        double protect_time_us = 0.0;
    };

    // Closes and opens pages of this process. Every page counts who watches its loads and who watches its stores,
    // and is as open as these allow. Any thread may call any method.
    //
    // With late closes, a page that stores fault on already loses its read access a little later, on another
    // thread and together with its neighbours. Until then a load sees the old bytes, which is right as long as
    // nothing has told the guest that there are new ones. So FinishCloses() has to come before each signal.
    class PageProtector final
    {
    public:
        static constexpr uint64_t PAGE_BYTES = 4096;
        static constexpr uint32_t WAKE_AFTER = 8; // Late closes. Fewer are left to FinishCloses().

        enum Watch : uint8_t { None = 0, Loads = 1, Stores = 2, Both = Loads | Stores };

        struct Options
        {
            bool late_closes = true;
            uint32_t max_gap_pages = 64; // Pages that are right already, between two that one call changes; 0: any.
        };

        explicit PageProtector(Options options);
        ~PageProtector();
        PageProtector(const PageProtector&) = delete;
        PageProtector& operator=(const PageProtector&) = delete;

        // Whole pages, open for loads and stores now.
        void AddBlock(uint8_t* base, uint64_t size);
        // Nobody may use the block meanwhile. It keeps the protection it has.
        void RemoveBlock(uint8_t* base);

        // Adds a watcher of these kinds to every page of the range, and takes one of those away. The range must
        // lie in one block, and nobody can take away what was not added.
        void Change(const uint8_t* at, uint64_t size, uint8_t add, uint8_t remove);
        // Whether nobody watches this kind of access in the range. The protection may follow in a moment.
        [[nodiscard]] bool Allows(const uint8_t* at, uint64_t size, bool store) const;

        // While it is odd, stores to the page fault and loads do not, and any change of the page changes it.
        // So bytes read after an odd stamp are still the same as long as the stamp is.
        [[nodiscard]] uint32_t Stamp(const uint8_t* at) const;
        // The range was written past its protection.
        void NoteWrite(const uint8_t* at, uint64_t size);

        // All late closes that were asked for so far have a number up to this one.
        [[nodiscard]] uint64_t Closes() const { return m_added.load(std::memory_order_acquire); }
        // Returns when these are made. The calling thread makes what no other has begun.
        void FinishCloses(uint64_t closes);

        [[nodiscard]] ProtectStats GetStats() const;

    private:
        enum class Mode : uint8_t { Open, NoStores, Closed };

        static constexpr uint32_t REGION_PAGES = 1024;

        struct Region
        {
            uint8_t* base = nullptr;
            uint32_t pages = 0;
            std::mutex mutex;
            // Held for every protection call, and taken before `mutex`. A late close gives `mutex` back during its
            // call, so whoever opens a page needs both.
            std::mutex protect;
            std::array<std::atomic<uint8_t>, REGION_PAGES> loads{};
            std::array<std::atomic<uint8_t>, REGION_PAGES> stores{};
            std::array<Mode, REGION_PAGES> now{}; // Of the last call.
            std::array<std::atomic<uint32_t>, REGION_PAGES> stamps{};
            bool queued = false;
            uint32_t late_begin = REGION_PAGES; // The late pages lie in here.
            uint32_t late_end = 0;

            [[nodiscard]] Mode Wanted(uint32_t page) const
            {
                assert(page < REGION_PAGES);
                return loads[page] != 0 ? Mode::Closed : stores[page] != 0 ? Mode::NoStores : Mode::Open;
            }
        };

        struct Block
        {
            uint8_t* base = nullptr;
            uint64_t size = 0;
            std::vector<std::unique_ptr<Region>> regions;
        };

        struct Late
        {
            Region* region = nullptr;
            uint64_t number = 0; // From 1, in the order of the queue.
        };

        [[nodiscard]] const Block* Find(const uint8_t* at) const;
        template <typename Fn>
        void ForEachRegion(const uint8_t* at, uint64_t size, Fn&& fn) const;

        static void Count(Region& region, uint32_t first, uint32_t last, uint8_t add, uint8_t remove);
        void Apply(Region& region, uint32_t first, uint32_t last);
        void Protect(uint8_t* at, uint64_t pages, Mode mode);
        // The next pages to change with one call from `first` on. Empty if there are none before `last`.
        [[nodiscard]] std::pair<uint32_t, uint32_t> NextRun(const Region& region, uint32_t first, uint32_t last) const;

        void AskToClose(Region& region, uint32_t first, uint32_t last);
        void CloseRegion(Region& region);
        void CloseQueued(uint64_t upto);
        void RunCloses();

        const Options m_options;
        mutable std::shared_mutex m_blocks_mutex;
        std::map<uintptr_t, Block> m_blocks;

        // A region's mutex comes before this one.
        std::mutex m_late_mutex;
        std::condition_variable m_wake;
        std::condition_variable m_done;
        std::deque<Late> m_queue;
        std::vector<uint64_t> m_active; // Numbers of the regions that are being closed.
        uint32_t m_unseen = 0;
        bool m_awake = false;
        bool m_stop = false;
        std::atomic<uint64_t> m_added{0};
        std::atomic<uint64_t> m_finished{0}; // All up to it are closed.

        std::atomic<uint64_t> m_calls{0}, m_pages{0}, m_asked{0}, m_made{0}, m_waits{0}, m_time_ns{0};
        std::thread m_thread; // Last, as it uses the others.
    };
} // namespace Kyty::GpuV2
