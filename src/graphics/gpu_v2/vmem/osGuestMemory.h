#pragma once

#include "graphics/gpu_v2/public/config.h"
#include "graphics/gpu_v2/public/guestMemory.h"
#include "graphics/gpu_v2/public/types.h"
#include "graphics/gpu_v2/vmem/pageProtector.h"

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

struct _CONTEXT;

namespace Kyty::GpuV2 {

class GpuV2Backend;

// What the page faults need from the renderer. All of it may be called from any thread, inside of a fault.
class IFaultClient {
public:
	virtual ~IFaultClient() = default;

	// The bytes as the guest has to see them, which may take a wait for the GPU. Opens the pages in which
	// it leaves nothing to wait for.
	virtual bool Load(uint64_t vaddr, void* dst, uint32_t size) = 0;
	// Puts what the guest stores in its memory and leaves the pages closed for stores. Never waits for the GPU. False if it
	// changed nothing.
	virtual bool Store(uint64_t vaddr, const void* src, uint64_t size) = 0;
	// Opens the pages of these bytes, which the guest stores itself after that.
	virtual void OpenForStore(GuestRange range) = 0;
	// Opens the page of these bytes, which were just stored, if nothing in it needs to see each store.
	virtual bool OpenHotPage(GuestRange written) = 0;
};

class BackendFaultClient final: public IFaultClient {
public:
	explicit BackendFaultClient(GpuV2Backend& backend): m_backend(backend) {}

	bool Load(uint64_t vaddr, void* dst, uint32_t size) override;
	bool Store(uint64_t vaddr, const void* src, uint64_t size) override;
	void OpenForStore(GuestRange range) override;
	bool OpenHotPage(GuestRange written) override;

private:
	GpuV2Backend& m_backend;
};

struct VmemStats {
	uint64_t hw_read_faults        = 0;
	uint64_t hw_write_faults       = 0;
	uint64_t loads_in_place        = 0;
	uint64_t stores_in_place       = 0;
	uint64_t fast_writes_ops       = 0; // Copies and fills that met a closed page.
	uint64_t fast_writes_bytes     = 0; // Of the parts on closed pages.
	uint64_t fast_writes_gpu       = 0; // Parts in a page with bytes the GPU wrote.
	uint64_t fast_writes_hot_opens = 0;
	uint64_t fast_writes_fallbacks = 0; // Parts that were stored like any other bytes after all.
	uint64_t virtual_protect_calls = 0;
	uint64_t pages_protected       = 0;
	uint64_t late_close_asked      = 0;
	uint64_t late_close_made       = 0;
	uint64_t late_close_waits      = 0;
	double   protect_total_us      = 0.0;
	double   fault_total_us        = 0.0; // With the waits for the GPU.
};

// Guest memory with the page protection and the page faults of the operating system. Every region is mapped twice: the
// guest's own view, whose pages close and open, and one that always is open, for the renderer.
//
// A signal to the guest is what the renderer writes here. Before each of these the late closes are made, so
// that a guest which waited for it cannot see old bytes. For any other signal, like the end of a call,
// use FinishCloses().
class OsGuestMemory final: public IGuestMemory {
public:
	static constexpr uint64_t PAGE_SIZE_BYTES = PageProtector::PAGE_BYTES;
	static constexpr uint32_t OPEN_AFTER      = 16; // Fast writes of one thread to a closed page.

	explicit OsGuestMemory(const GpuV2Config& config);
	~OsGuestMemory() override;
	OsGuestMemory(const OsGuestMemory&)            = delete;
	OsGuestMemory& operator=(const OsGuestMemory&) = delete;

	// Faults in the guest's view go to the client from now on. Without one they are errors like any other.
	[[nodiscard]] bool Initialize(IFaultClient& client, std::string* err);
	// No thread may use the guest's view meanwhile. The regions stay.
	void               Shutdown();

	// Zero-filled and rounded out to whole pages. False if empty, if it overlaps a mapped region, or without memory.
	bool MapRegion(uint64_t base, uint64_t size);
	// Unmaps the whole region that starts at base. Tell the renderer first.
	bool UnmapRegion(uint64_t base);

	// Null if not mapped. Only the addresses of one region lie side by side.
	[[nodiscard]] uint8_t* GuestPtr(uint64_t vaddr) const;
	[[nodiscard]] uint8_t* BackingPtr(uint64_t vaddr) const;

	bool Read(uint64_t vaddr, void* dst, uint64_t size) const override;
	bool Write(uint64_t vaddr, const void* src, uint64_t size) override;

	[[nodiscard]] bool     IsMapped(uint64_t vaddr, uint64_t size) const override;
	[[nodiscard]] uint64_t MappingGeneration(uint64_t vaddr) const override;

	bool ProtectRange(uint64_t vaddr, uint64_t size, bool block_read, bool block_write) override;
	bool UnprotectRange(uint64_t vaddr, uint64_t size) override;

	// For the copies and fills of the guest's libraries. They take pointers to anything, and only those into the
	// guest's view are special: closed pages there cause no faults. The source may be there too, and may overlap.
	void FastMemcpy(void* dst, const void* src, uint64_t size) { FastMemmove(dst, src, size); }
	void FastMemmove(void* dst, const void* src, uint64_t size);
	void FastMemset(void* dst, uint8_t value, uint64_t size);

	// Whether an access of the guest would go through now, by what the renderer asked for.
	[[nodiscard]] bool     Allows(uint64_t vaddr, uint64_t size, bool store) const;
	[[nodiscard]] uint32_t Stamp(uint64_t vaddr) const;
	void                   FinishCloses() { m_protector.FinishCloses(m_protector.Closes()); }

	[[nodiscard]] VmemStats GetStats() const;

private:
	enum PageBits : uint8_t { BlockRead = PageProtector::Loads, BlockWrite = PageProtector::Stores };

	struct Region {
		uint64_t                                base       = 0;
		uint64_t                                size       = 0;
		uint64_t                                generation = 0;
		uint8_t*                                guest      = nullptr;
		uint8_t*                                backing    = nullptr;
		std::unique_ptr<std::atomic<uint8_t>[]> pages; // PageBits. Changed under m_bits_mutex.
	};
	struct Unmapped {
		uint64_t base       = 0;
		uint64_t size       = 0;
		uint64_t generation = 0;
	};
	// A place in the guest's view.
	struct Place {
		uint64_t vaddr = 0;
		uint64_t left  = 0; // Bytes to the end of the region; 0 if there is none.
		bool     mixed = false; // The GPU wrote something in this page that is not in guest memory yet.
	};
	struct Handler; // The system's side.

	// The caller holds m_regions_mutex.
	[[nodiscard]] const Region* FindMapped(uint64_t vaddr) const;
	[[nodiscard]] bool          IsMappedLocked(uint64_t vaddr, uint64_t size) const;
	template <typename Fn>
	void ForEachPart(uint64_t vaddr, uint64_t size, Fn&& fn) const;

	bool                SetPages(uint64_t vaddr, uint64_t size, uint8_t bits);
	static bool         MapViews(uint64_t size, Region& region);
	static void         UnmapViews(const Region& region);
	[[nodiscard]] Place FindPlace(const void* at) const;

	// Whether the thread can go on.
	bool OnFault(_CONTEXT& context, const uint8_t* at, bool store);
	bool LoadPage(uint64_t vaddr);
	bool LoadInPlace(_CONTEXT& context, const uint8_t* at);
	bool StoreInPlace(_CONTEXT& context, const uint8_t* at);
	bool StoreClosed(uint64_t vaddr, const void* src, uint64_t size);
	void WriteStaged(uint8_t* dst, const uint8_t* stage, uint64_t size, bool& met_closed);

	const GpuV2Config m_config;
	PageProtector     m_protector;
	IFaultClient*     m_client = nullptr;
	std::atomic<int>  m_in_handler {0};

	mutable std::shared_mutex  m_regions_mutex;
	std::map<uint64_t, Region> m_regions;
	std::vector<Unmapped>      m_unmapped; // For their generations.
	uint64_t                   m_next_generation = 1;
	std::mutex                 m_bits_mutex;

	std::atomic<uint64_t> m_read_faults {0}, m_write_faults {0}, m_loads {0}, m_stores {0}, m_fast_ops {0},
	    m_fast_bytes {0}, m_fast_gpu {0}, m_fast_opens {0}, m_fast_fallbacks {0}, m_fault_ns {0};
};

} // namespace Kyty::GpuV2
