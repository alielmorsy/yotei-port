#include "graphics/gpu_v2/public/guestMemory.h"

#include <algorithm>
#include <cstring>

namespace Kyty::GpuV2 {

namespace {

constexpr uint64_t PAGE_MASK = FakeGuestMemory::PAGE_SIZE_BYTES - 1;

bool EndsInAddressSpace(uint64_t vaddr, uint64_t size) {
	return size <= UINT64_MAX - vaddr;
}

// Rounds out to whole pages. False if the end does not fit.
bool RoundToPages(uint64_t& vaddr, uint64_t& size) {
	if (!EndsInAddressSpace(vaddr, size) || vaddr + size > UINT64_MAX - PAGE_MASK) {
		return false;
	}
	const uint64_t end = (vaddr + size + PAGE_MASK) & ~PAGE_MASK;
	vaddr &= ~PAGE_MASK;
	size = end - vaddr;
	return true;
}

} // namespace

const FakeGuestMemory::Region* FakeGuestMemory::FindMapped(uint64_t vaddr) const {
	const auto region = std::ranges::find_if(m_regions, [vaddr](const Region& r) {
		return r.mapped && vaddr >= r.base && vaddr - r.base < r.size;
	});
	return region != m_regions.end() ? &*region : nullptr;
}

bool FakeGuestMemory::IsMappedLocked(uint64_t vaddr, uint64_t size) const {
	if (!EndsInAddressSpace(vaddr, size)) {
		return false;
	}
	// A range may cross from one region into the next.
	for (const uint64_t end = vaddr + size; vaddr < end;) {
		const Region* region = FindMapped(vaddr);
		if (region == nullptr) {
			return false;
		}
		vaddr = region->base + region->size;
	}
	return true;
}

bool FakeGuestMemory::IsBlockedLocked(uint64_t vaddr, uint64_t size, uint8_t bits) const {
	if (size == 0) {
		return false;
	}
	for (uint64_t page = vaddr & ~PAGE_MASK; page < vaddr + size; page += PAGE_SIZE_BYTES) {
		const Region* region = FindMapped(page);
		if ((region->pages[(page - region->base) / PAGE_SIZE_BYTES] & bits) != 0) {
			return true;
		}
	}
	return false;
}

bool FakeGuestMemory::MapRegion(uint64_t base, uint64_t size) {
	if (size == 0 || !RoundToPages(base, size)) {
		return false;
	}
	const std::scoped_lock lock(m_mutex);
	const auto             overlaps = [base, size](const Region& r) {
		return r.mapped && base < r.base + r.size && r.base < base + size;
	};
	if (std::ranges::any_of(m_regions, overlaps)) {
		return false;
	}
	auto region = std::ranges::find_if(
	    m_regions, [base, size](const Region& r) { return r.base == base && r.size == size; });
	if (region == m_regions.end()) {
		region = m_regions.emplace(m_regions.end());
	}
	region->base       = base;
	region->size       = size;
	region->generation = m_next_generation++;
	region->mapped     = true;
	region->data.assign(size, 0);
	region->pages.assign(size / PAGE_SIZE_BYTES, 0);
	return true;
}

bool FakeGuestMemory::UnmapRegion(uint64_t base) {
	base &= ~PAGE_MASK;
	const std::scoped_lock lock(m_mutex);
	const auto             region = std::ranges::find_if(
        m_regions, [base](const Region& r) { return r.mapped && r.base == base; });
	if (region == m_regions.end()) {
		return false;
	}
	region->mapped     = false;
	region->generation = m_next_generation++;
	region->data       = {};
	region->pages      = {};
	return true;
}

void FakeGuestMemory::ReadLocked(uint64_t vaddr, void* dst, uint64_t size) const {
	for (auto* to = static_cast<uint8_t*>(dst); size != 0;) {
		const Region*  region = FindMapped(vaddr);
		const uint64_t offset = vaddr - region->base;
		const uint64_t part   = std::min(size, region->size - offset);
		std::memcpy(to, region->data.data() + offset, part);
		to += part;
		vaddr += part;
		size -= part;
	}
}

void FakeGuestMemory::WriteLocked(uint64_t vaddr, const void* src, uint64_t size) {
	for (const auto* from = static_cast<const uint8_t*>(src); size != 0;) {
		auto*          region = const_cast<Region*>(FindMapped(vaddr));
		const uint64_t offset = vaddr - region->base;
		const uint64_t part   = std::min(size, region->size - offset);
		std::memcpy(region->data.data() + offset, from, part);
		from += part;
		vaddr += part;
		size -= part;
	}
}

bool FakeGuestMemory::Read(uint64_t vaddr, void* dst, uint64_t size) const {
	const std::scoped_lock lock(m_mutex);
	if (!IsMappedLocked(vaddr, size)) {
		return false;
	}
	ReadLocked(vaddr, dst, size);
	return true;
}

bool FakeGuestMemory::Write(uint64_t vaddr, const void* src, uint64_t size) {
	const std::scoped_lock lock(m_mutex);
	if (!IsMappedLocked(vaddr, size)) {
		return false;
	}
	WriteLocked(vaddr, src, size);
	return true;
}

bool FakeGuestMemory::IsMapped(uint64_t vaddr, uint64_t size) const {
	const std::scoped_lock lock(m_mutex);
	return IsMappedLocked(vaddr, size);
}

uint64_t FakeGuestMemory::MappingGeneration(uint64_t vaddr) const {
	const std::scoped_lock lock(m_mutex);
	// Regions of the past may overlap; the last change has the highest number.
	uint64_t generation = 0;
	for (const Region& region: m_regions) {
		if (vaddr >= region.base && vaddr - region.base < region.size) {
			generation = std::max(generation, region.generation);
		}
	}
	return generation;
}

bool FakeGuestMemory::SetPages(uint64_t vaddr, uint64_t size, uint8_t bits) {
	if (!RoundToPages(vaddr, size)) {
		return false;
	}
	const std::scoped_lock lock(m_mutex);
	if (!IsMappedLocked(vaddr, size)) {
		return false;
	}
	for (uint64_t page = vaddr; page < vaddr + size; page += PAGE_SIZE_BYTES) {
		auto* region = const_cast<Region*>(FindMapped(page));
		region->pages[(page - region->base) / PAGE_SIZE_BYTES] = bits;
	}
	return true;
}

bool FakeGuestMemory::ProtectRange(uint64_t vaddr, uint64_t size, bool block_read,
                                   bool block_write) {
	protect_calls.fetch_add(1, std::memory_order_relaxed);
	return size == 0 || SetPages(vaddr, size,
	                             static_cast<uint8_t>((block_read ? BlockRead : 0) |
	                                                  (block_write ? BlockWrite : 0)));
}

bool FakeGuestMemory::UnprotectRange(uint64_t vaddr, uint64_t size) {
	unprotect_calls.fetch_add(1, std::memory_order_relaxed);
	return size == 0 || SetPages(vaddr, size, 0);
}

template <typename Copy>
bool FakeGuestMemory::GuestAccess(uint64_t vaddr, uint64_t size, bool is_write, const Copy& copy) {
	// The processor has no write-only pages, so a page closed for reads faults on writes too.
	const uint8_t bits = is_write ? BlockRead | BlockWrite : BlockRead;
	for (const bool after_fault: {false, true}) {
		{
			const std::scoped_lock lock(m_mutex);
			if (!IsMappedLocked(vaddr, size)) {
				return false;
			}
			if (!IsBlockedLocked(vaddr, size, bits)) {
				copy();
				return true;
			}
		}
		if (after_fault) {
			break;
		}
		(is_write ? fault_writes : fault_reads).fetch_add(1, std::memory_order_relaxed);
		if (m_fault_handler) {
			m_fault_handler(vaddr, size, is_write);
		}
	}
	return false;
}

bool FakeGuestMemory::GuestRead(uint64_t vaddr, void* dst, uint64_t size) {
	return GuestAccess(vaddr, size, false, [&] { ReadLocked(vaddr, dst, size); });
}

bool FakeGuestMemory::GuestWrite(uint64_t vaddr, const void* src, uint64_t size) {
	return GuestAccess(vaddr, size, true, [&] { WriteLocked(vaddr, src, size); });
}

} // namespace Kyty::GpuV2
