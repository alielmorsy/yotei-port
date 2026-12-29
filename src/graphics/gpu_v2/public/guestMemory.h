#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

namespace Kyty::GpuV2 {

// The backend's view of guest memory. Every method may be called from any thread.
class IGuestMemory {
public:
	virtual ~IGuestMemory() = default;

	// The backend's own access: ignores page protection and never faults. False, with nothing copied,
	// if a part of the range is not mapped.
	virtual bool Read(uint64_t vaddr, void* dst, uint64_t size) const  = 0;
	virtual bool Write(uint64_t vaddr, const void* src, uint64_t size) = 0;

	[[nodiscard]] virtual bool IsMapped(uint64_t vaddr, uint64_t size) const = 0;

	// Grows with every map and unmap of this address, and is 0 if it was never mapped. Unmapped
	// memory keeps a generation of its own, so ask IsMapped() too.
	[[nodiscard]] virtual uint64_t MappingGeneration(uint64_t vaddr) const = 0;

	// Sets (does not add to) the protection of every page the range touches. False, with nothing
	// changed, if a part of those is not mapped.
	virtual bool ProtectRange(uint64_t vaddr, uint64_t size, bool block_read, bool block_write) = 0;
	virtual bool UnprotectRange(uint64_t vaddr, uint64_t size)                                  = 0;
};

// Guest memory without a guest, for tests and the demo.
class FakeGuestMemory final: public IGuestMemory {
public:
	static constexpr uint64_t PAGE_SIZE_BYTES = 4096;

	// Called for a guest access to a protected page, without a lock held.
	using FaultHandler = std::function<void(uint64_t vaddr, uint64_t size, bool is_write)>;

	// Zero-filled and rounded out to whole pages. False if empty or if it overlaps a mapped region.
	bool MapRegion(uint64_t base, uint64_t size);
	// Unmaps the whole region that starts at base.
	bool UnmapRegion(uint64_t base);

	bool Read(uint64_t vaddr, void* dst, uint64_t size) const override;
	bool Write(uint64_t vaddr, const void* src, uint64_t size) override;

	[[nodiscard]] bool     IsMapped(uint64_t vaddr, uint64_t size) const override;
	[[nodiscard]] uint64_t MappingGeneration(uint64_t vaddr) const override;

	bool ProtectRange(uint64_t vaddr, uint64_t size, bool block_read, bool block_write) override;
	bool UnprotectRange(uint64_t vaddr, uint64_t size) override;

	// Set it before other threads use this object.
	void SetFaultHandler(FaultHandler handler) { m_fault_handler = std::move(handler); }

	// Access by the guest's processor. On a protected page it counts a fault and calls the handler,
	// which has to lift the protection as the real one does; false if it is still there afterwards.
	bool GuestRead(uint64_t vaddr, void* dst, uint64_t size);
	bool GuestWrite(uint64_t vaddr, const void* src, uint64_t size);

	std::atomic<uint64_t> protect_calls {0};
	std::atomic<uint64_t> unprotect_calls {0};
	std::atomic<uint64_t> fault_reads {0};
	std::atomic<uint64_t> fault_writes {0};

private:
	enum PageBits : uint8_t { BlockRead = 1, BlockWrite = 2 };

	struct Region {
		uint64_t             base       = 0;
		uint64_t             size       = 0;
		uint64_t             generation = 0;
		bool                 mapped     = false;
		std::vector<uint8_t> data;
		std::vector<uint8_t> pages; // PageBits
	};

	// The caller holds m_mutex.
	[[nodiscard]] const Region* FindMapped(uint64_t vaddr) const;
	[[nodiscard]] bool          IsMappedLocked(uint64_t vaddr, uint64_t size) const;
	[[nodiscard]] bool IsBlockedLocked(uint64_t vaddr, uint64_t size, uint8_t bits) const;

	template <typename Copy>
	bool GuestAccess(uint64_t vaddr, uint64_t size, bool is_write, const Copy& copy);
	bool SetPages(uint64_t vaddr, uint64_t size, uint8_t bits);
	void ReadLocked(uint64_t vaddr, void* dst, uint64_t size) const;
	void WriteLocked(uint64_t vaddr, const void* src, uint64_t size);

	mutable std::mutex  m_mutex;
	std::vector<Region> m_regions; // Unmapped ones stay, for their generation.
	uint64_t            m_next_generation = 1;
	FaultHandler        m_fault_handler;
};

} // namespace Kyty::GpuV2
