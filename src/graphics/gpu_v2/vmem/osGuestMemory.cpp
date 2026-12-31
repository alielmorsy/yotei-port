#include "graphics/gpu_v2/vmem/osGuestMemory.h"

#include "graphics/gpu_v2/exec/gpuV2Backend.h"
#include "graphics/gpu_v2/vmem/x64Access.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace Kyty::GpuV2 {

namespace {

constexpr uint64_t PAGE      = OsGuestMemory::PAGE_SIZE_BYTES;
constexpr uint64_t PAGE_MASK = PAGE - 1;

// The memory whose guest is storing right now. That is no signal of the renderer.
thread_local const OsGuestMemory* t_guest_stores = nullptr;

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

// ---------------------------------------------------------------------------------------------------------
// The renderer

bool BackendFaultClient::Load(uint64_t vaddr, void* dst, uint32_t size) {
	return m_backend.RequestReadback(vaddr, dst, size, nullptr);
}
bool BackendFaultClient::Store(uint64_t vaddr, const void* src, uint64_t size) {
	return m_backend.StoreInPlace(vaddr, src, size);
}
void BackendFaultClient::OpenForStore(GuestRange range) {
	m_backend.NotifyCpuWriteFault(range);
}
bool BackendFaultClient::OpenHotPage(GuestRange written) {
	return m_backend.OpenHotPage(written);
}

// ---------------------------------------------------------------------------------------------------------
// Faults, as the system reports them

#ifdef _WIN32

struct OsGuestMemory::Handler {
	static inline std::shared_mutex           mutex;
	static inline std::vector<OsGuestMemory*> memories;
	static inline void*                       handle = nullptr;

	static LONG CALLBACK OnException(EXCEPTION_POINTERS* exception) {
		const auto& record = *exception->ExceptionRecord;
		if (record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 ||
		    record.ExceptionInformation[0] > 1) {
			return EXCEPTION_CONTINUE_SEARCH; // Not a load or a store.
		}
		const auto* const at     = reinterpret_cast<const uint8_t*>(record.ExceptionInformation[1]);
		OsGuestMemory*    memory = nullptr;
		{
			std::shared_lock lock {mutex};
			for (auto* const candidate: memories) {
				if (candidate->FindPlace(at).left != 0) {
					memory = candidate;
					memory->m_in_handler.fetch_add(1); // Shutdown() waits for it.
					break;
				}
			}
		}
		if (memory == nullptr) {
			return EXCEPTION_CONTINUE_SEARCH; // Somebody else's, or a real crash.
		}
		const bool done = memory->OnFault(*exception->ContextRecord, at, record.ExceptionInformation[0] == 1);
		memory->m_in_handler.fetch_sub(1);
		return done ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
	}

	static bool Add(OsGuestMemory* memory) {
		std::unique_lock lock {mutex};
		if (handle == nullptr) {
			handle = AddVectoredExceptionHandler(1, OnException);
		}
		if (handle == nullptr) {
			return false;
		}
		memories.push_back(memory);
		return true;
	}

	static void Remove(OsGuestMemory* memory) {
		{
			std::unique_lock lock {mutex};
			if (std::erase(memories, memory) != 0 && memories.empty()) {
				RemoveVectoredExceptionHandler(handle);
				handle = nullptr;
			}
		}
		while (memory->m_in_handler.load() != 0) {
			std::this_thread::yield();
		}
	}
};

bool OsGuestMemory::MapViews(uint64_t size, Region& region) {
	const HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
	                                          static_cast<DWORD>(size >> 32), static_cast<DWORD>(size), nullptr);
	if (section == nullptr) {
		return false;
	}
	region.guest   = static_cast<uint8_t*>(MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, size));
	region.backing = static_cast<uint8_t*>(MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, size));
	CloseHandle(section); // The views keep it.
	if (region.guest != nullptr && region.backing != nullptr) {
		return true;
	}
	UnmapViews(region);
	return false;
}

void OsGuestMemory::UnmapViews(const Region& region) {
	for (uint8_t* const view: {region.guest, region.backing}) {
		if (view != nullptr) {
			UnmapViewOfFile(view);
		}
	}
}

#else

// shortcut: memory only. Faults need a SIGSEGV handler and the registers of ucontext_t, once this runs on Linux.
struct OsGuestMemory::Handler {
	static bool Add(OsGuestMemory*) { return false; }
	static void Remove(OsGuestMemory*) {}
};

bool OsGuestMemory::MapViews(uint64_t size, Region& region) {
	const int file = ::memfd_create("kyty_guest", MFD_CLOEXEC);
	if (file < 0) {
		return false;
	}
	const auto map = [&]() -> uint8_t* {
		void* const view = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
		return view != MAP_FAILED ? static_cast<uint8_t*>(view) : nullptr;
	};
	region.size = size; // For UnmapViews().
	if (::ftruncate(file, static_cast<off_t>(size)) == 0) {
		region.guest   = map();
		region.backing = map();
	}
	::close(file);
	if (region.guest != nullptr && region.backing != nullptr) {
		return true;
	}
	UnmapViews(region);
	return false;
}

void OsGuestMemory::UnmapViews(const Region& region) {
	for (uint8_t* const view: {region.guest, region.backing}) {
		if (view != nullptr) {
			::munmap(view, region.size);
		}
	}
}

#endif

// ---------------------------------------------------------------------------------------------------------
// Memory

OsGuestMemory::OsGuestMemory(const GpuV2Config& config)
    : m_config(config),
      m_protector({.late_closes = config.vmem_late_closes, .max_gap_pages = config.vmem_protect_max_gap_pages}) {}

OsGuestMemory::~OsGuestMemory() {
	Shutdown();
	for (const auto& [base, region]: m_regions) {
		m_protector.RemoveBlock(region.guest);
		UnmapViews(region);
	}
}

bool OsGuestMemory::Initialize(IFaultClient& client, std::string* err) {
	if (m_client != nullptr) {
		if (err != nullptr) {
			*err = "initialized already";
		}
		return false;
	}
	m_client = &client;
	if (!Handler::Add(this)) {
		m_client = nullptr;
		if (err != nullptr) {
			*err = "the system takes no handler for page faults";
		}
		return false;
	}
	return true;
}

void OsGuestMemory::Shutdown() {
	if (m_client != nullptr) {
		Handler::Remove(this);
		m_client = nullptr;
	}
}

const OsGuestMemory::Region* OsGuestMemory::FindMapped(uint64_t vaddr) const {
	const auto next = m_regions.upper_bound(vaddr);
	if (next == m_regions.begin()) {
		return nullptr;
	}
	const Region& region = std::prev(next)->second;
	return vaddr - region.base < region.size ? &region : nullptr;
}

bool OsGuestMemory::IsMappedLocked(uint64_t vaddr, uint64_t size) const {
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

// Calls fn(region, offset in it, bytes, bytes of the range before them). All of the range is mapped.
template <typename Fn>
void OsGuestMemory::ForEachPart(uint64_t vaddr, uint64_t size, Fn&& fn) const {
	for (uint64_t done = 0; done < size;) {
		const Region&  region = *FindMapped(vaddr + done);
		const uint64_t offset = vaddr + done - region.base;
		const uint64_t part   = std::min(size - done, region.size - offset);
		fn(region, offset, part, done);
		done += part;
	}
}

bool OsGuestMemory::MapRegion(uint64_t base, uint64_t size) {
	if (size == 0 || !RoundToPages(base, size)) {
		return false;
	}
	std::unique_lock lock {m_regions_mutex};
	const auto       next = m_regions.lower_bound(base);
	if ((next != m_regions.end() && next->first < base + size) || FindMapped(base) != nullptr) {
		return false;
	}
	Region region {.base = base, .size = size};
	if (!MapViews(size, region)) {
		return false;
	}
	region.generation = m_next_generation++;
	region.pages      = std::make_unique<std::atomic<uint8_t>[]>(size / PAGE);
	m_protector.AddBlock(region.guest, size);
	std::erase_if(m_unmapped, [&](const Unmapped& old) { return old.base >= base && old.base + old.size <= base + size; });
	m_regions.emplace(base, std::move(region));
	return true;
}

bool OsGuestMemory::UnmapRegion(uint64_t base) {
	base &= ~PAGE_MASK;
	std::unique_lock lock {m_regions_mutex};
	const auto       found = m_regions.find(base);
	if (found == m_regions.end()) {
		return false;
	}
	const Region& region = found->second;
	m_protector.RemoveBlock(region.guest);
	UnmapViews(region);
	m_unmapped.push_back({region.base, region.size, m_next_generation++});
	m_regions.erase(found);
	return true;
}

uint8_t* OsGuestMemory::GuestPtr(uint64_t vaddr) const {
	std::shared_lock lock {m_regions_mutex};
	const Region*    region = FindMapped(vaddr);
	return region != nullptr ? region->guest + (vaddr - region->base) : nullptr;
}

uint8_t* OsGuestMemory::BackingPtr(uint64_t vaddr) const {
	std::shared_lock lock {m_regions_mutex};
	const Region*    region = FindMapped(vaddr);
	return region != nullptr ? region->backing + (vaddr - region->base) : nullptr;
}

bool OsGuestMemory::Read(uint64_t vaddr, void* dst, uint64_t size) const {
	std::shared_lock lock {m_regions_mutex};
	if (!IsMappedLocked(vaddr, size)) {
		return false;
	}
	ForEachPart(vaddr, size, [&](const Region& region, uint64_t offset, uint64_t part, uint64_t done) {
		std::memcpy(static_cast<uint8_t*>(dst) + done, region.backing + offset, part);
	});
	return true;
}

bool OsGuestMemory::Write(uint64_t vaddr, const void* src, uint64_t size) {
	if (t_guest_stores != this) {
		FinishCloses(); // The guest may wait for just these bytes, and then load others.
	}
	std::shared_lock lock {m_regions_mutex};
	if (!IsMappedLocked(vaddr, size)) {
		return false;
	}
	ForEachPart(vaddr, size, [&](const Region& region, uint64_t offset, uint64_t part, uint64_t done) {
		uint8_t* const       to   = region.backing + offset;
		const uint8_t* const from = static_cast<const uint8_t*>(src) + done;
		// Another thread that waits for a label must not see half of it.
		if (part == 8 && offset % 8 == 0) {
			uint64_t value = 0;
			std::memcpy(&value, from, sizeof(value));
			std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(to)).store(value, std::memory_order_release);
		} else if (part == 4 && offset % 4 == 0) {
			uint32_t value = 0;
			std::memcpy(&value, from, sizeof(value));
			std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(to)).store(value, std::memory_order_release);
		} else {
			std::memcpy(to, from, part);
		}
		m_protector.NoteWrite(region.guest + offset, part);
	});
	return true;
}

bool OsGuestMemory::IsMapped(uint64_t vaddr, uint64_t size) const {
	std::shared_lock lock {m_regions_mutex};
	return IsMappedLocked(vaddr, size);
}

uint64_t OsGuestMemory::MappingGeneration(uint64_t vaddr) const {
	std::shared_lock lock {m_regions_mutex};
	if (const Region* region = FindMapped(vaddr); region != nullptr) [[likely]] {
		return region->generation;
	}
	// Those of the past may overlap; the last change has the highest number.
	uint64_t generation = 0;
	for (const Unmapped& old: m_unmapped) {
		if (vaddr >= old.base && vaddr - old.base < old.size) {
			generation = std::max(generation, old.generation);
		}
	}
	return generation;
}

bool OsGuestMemory::SetPages(uint64_t vaddr, uint64_t size, uint8_t bits) {
	if (size == 0) {
		return true;
	}
	if (!RoundToPages(vaddr, size)) {
		return false;
	}
	std::shared_lock lock {m_regions_mutex};
	if (!IsMappedLocked(vaddr, size)) {
		return false;
	}
	std::scoped_lock bits_lock {m_bits_mutex};
	ForEachPart(vaddr, size, [&](const Region& region, uint64_t offset, uint64_t part, uint64_t) {
		const uint64_t end = (offset + part) / PAGE;
		for (uint64_t page = offset / PAGE; page < end;) {
			// As many as were the same before change together.
			const uint8_t old  = region.pages[page].load(std::memory_order_relaxed);
			uint64_t      next = page;
			for (; next < end && region.pages[next].load(std::memory_order_relaxed) == old; ++next) {
				region.pages[next].store(bits, std::memory_order_release);
			}
			if (old != bits) {
				m_protector.Change(region.guest + page * PAGE, (next - page) * PAGE,
				                   static_cast<uint8_t>(bits & ~old), static_cast<uint8_t>(old & ~bits));
			}
			page = next;
		}
	});
	return true;
}

bool OsGuestMemory::ProtectRange(uint64_t vaddr, uint64_t size, bool block_read, bool block_write) {
	return SetPages(vaddr, size, static_cast<uint8_t>((block_read ? BlockRead : 0) | (block_write ? BlockWrite : 0)));
}

bool OsGuestMemory::UnprotectRange(uint64_t vaddr, uint64_t size) {
	return SetPages(vaddr, size, 0);
}

bool OsGuestMemory::Allows(uint64_t vaddr, uint64_t size, bool store) const {
	std::shared_lock lock {m_regions_mutex};
	if (!IsMappedLocked(vaddr, size)) {
		return false;
	}
	bool allows = true;
	ForEachPart(vaddr, size, [&](const Region& region, uint64_t offset, uint64_t part, uint64_t) {
		allows &= m_protector.Allows(region.guest + offset, part, store);
	});
	return allows;
}

uint32_t OsGuestMemory::Stamp(uint64_t vaddr) const {
	const uint8_t* const at = GuestPtr(vaddr);
	return at != nullptr ? m_protector.Stamp(at) : 0;
}

// shortcut: looks at every region, use an index by pointer once there are hundreds of them.
OsGuestMemory::Place OsGuestMemory::FindPlace(const void* at) const {
	const auto       address = reinterpret_cast<uintptr_t>(at);
	std::shared_lock lock {m_regions_mutex};
	for (const auto& [base, region]: m_regions) {
		const uint64_t offset = address - reinterpret_cast<uintptr_t>(region.guest);
		if (offset < region.size) {
			return {.vaddr = base + offset,
			        .left  = region.size - offset,
			        .mixed = (region.pages[offset / PAGE].load(std::memory_order_acquire) & BlockRead) != 0};
		}
	}
	return {};
}

// ---------------------------------------------------------------------------------------------------------
// Faults

// No lock is held here, as the client takes its own and then comes back to this class.
bool OsGuestMemory::OnFault([[maybe_unused]] _CONTEXT& context, const uint8_t* at, bool store) {
	// The renderer can close a page again before the thread is back at its instruction, and then it faults anew.
	// But if that never ends, the GPU's bytes cannot be had, and a crash tells more than a hang.
	constexpr uint32_t    MOST_TRIES = 100'000;
	thread_local uint32_t tries      = 0;
	const auto            start      = std::chrono::steady_clock::now();
	(store ? m_write_faults : m_read_faults).fetch_add(1, std::memory_order_relaxed);
	const Place place = FindPlace(at);
	if (place.left == 0) {
		return false; // Unmapped meanwhile.
	}
	bool done     = m_protector.Allows(at, 1, store); // Then another thread opened it.
	bool in_place = false;
	if (!done && store) {
		in_place = m_config.vmem_store_in_place && place.mixed && StoreInPlace(context, at);
		// What the GPU wrote has to come back before the page opens, as an addition needs the old bytes. OpenForStore()
		// does that too, also for what came after FindPlace(), but only this tells if it cannot be had.
		done = in_place || !place.mixed || LoadPage(place.vaddr);
		if (done && !in_place) {
			m_client->OpenForStore({place.vaddr, 1});
		}
	} else if (!done) {
		in_place = m_config.vmem_load_in_place && LoadInPlace(context, at);
		done     = in_place || LoadPage(place.vaddr);
	}
	tries = in_place || m_protector.Allows(at, 1, store) ? 0 : tries + 1;
	const auto time = std::chrono::steady_clock::now() - start;
	m_fault_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(time).count()),
	                     std::memory_order_relaxed);
	return done && tries < MOST_TRIES;
}

// Brings back everything the GPU wrote there, as the page opens as a whole.
bool OsGuestMemory::LoadPage(uint64_t vaddr) {
	std::array<uint8_t, PAGE> page;
	return m_client->Load(vaddr & ~PAGE_MASK, page.data(), PAGE);
}

#ifdef _WIN32

bool OsGuestMemory::LoadInPlace(_CONTEXT& context, const uint8_t* at) {
	MemoryAccess access;
	if (!DecodeAccess(context, access) || access.store || !access.Covers(reinterpret_cast<uintptr_t>(at))) {
		return false;
	}
	const Place place = FindPlace(reinterpret_cast<const void*>(access.address));
	uint8_t     bytes[MemoryAccess::MAX_BYTES];
	if (access.size > place.left || !m_client->Load(place.vaddr, bytes, access.size) ||
	    !SetLoadedBytes(context, access, bytes)) {
		return false;
	}
	Skip(context, access);
	m_loads.fetch_add(1, std::memory_order_relaxed);
	return true;
}

bool OsGuestMemory::StoreInPlace(_CONTEXT& context, const uint8_t* at) {
	MemoryAccess access;
	if (!DecodeAccess(context, access) || !access.store || !access.Covers(reinterpret_cast<uintptr_t>(at))) {
		return false;
	}
	const Place place = FindPlace(reinterpret_cast<const void*>(access.address));
	uint8_t     bytes[MemoryAccess::MAX_BYTES];
	GetStoredBytes(context, access, bytes);
	if (access.size > place.left || !StoreClosed(place.vaddr, bytes, access.size)) {
		return false;
	}
	Skip(context, access);
	m_stores.fetch_add(1, std::memory_order_relaxed);
	return true;
}

#else

bool OsGuestMemory::LoadInPlace(_CONTEXT&, const uint8_t*) {
	return false;
}
bool OsGuestMemory::StoreInPlace(_CONTEXT&, const uint8_t*) {
	return false;
}

#endif

bool OsGuestMemory::StoreClosed(uint64_t vaddr, const void* src, uint64_t size) {
	t_guest_stores  = this;
	const bool done = m_client->Store(vaddr, src, size);
	t_guest_stores  = nullptr;
	return done;
}

// ---------------------------------------------------------------------------------------------------------
// Fast writes

// A part within one page. Its bytes are in `stage` and nowhere else: the source may be overwritten already.
void OsGuestMemory::WriteStaged(uint8_t* dst, const uint8_t* stage, uint64_t size, bool& met_closed) {
	const Place place = FindPlace(dst);
	if (place.left < size || m_protector.Allows(dst, size, true)) {
		std::memcpy(dst, stage, size); // It faults if the page closes meanwhile.
		return;
	}
	if (!StoreClosed(place.vaddr, stage, size)) [[unlikely]] {
		m_fast_fallbacks.fetch_add(1, std::memory_order_relaxed);
		std::memcpy(dst, stage, size);
		return;
	}
	met_closed = true;
	m_fast_bytes.fetch_add(size, std::memory_order_relaxed);
	if (place.mixed) {
		m_fast_gpu.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	struct HotPage {
		uintptr_t page  = 0;
		uint32_t  count = 0;
	};
	thread_local std::array<HotPage, 8> hot_pages {};
	const uintptr_t                     page = reinterpret_cast<uintptr_t>(dst) / PAGE;
	auto&                               hot  = hot_pages[page % hot_pages.size()];
	if (hot.page != page) {
		hot = {page, 0};
	}
	if (++hot.count >= OPEN_AFTER) {
		hot.count = 0;
		// Only of the stored bytes does the renderer learn anything, not of those beside them.
		if (m_client->OpenHotPage({place.vaddr, size})) {
			m_fast_opens.fetch_add(1, std::memory_order_relaxed);
		}
	}
}

void OsGuestMemory::FastMemmove(void* dst, const void* src, uint64_t size) {
	auto* const       to   = static_cast<uint8_t*>(dst);
	const auto* const from = static_cast<const uint8_t*>(src);
	if (!m_config.vmem_fast_writes || m_client == nullptr || size == 0 || FindPlace(dst).left < size ||
	    m_protector.Allows(to, size, true)) {
		std::memmove(dst, src, size);
		return;
	}
	alignas(32) std::array<uint8_t, PAGE> stage{};
	bool                                  met_closed = false;
	const auto                            part       = [&](uint64_t begin, uint64_t end) {
        const Place source = FindPlace(from + begin);
        if (source.left < end - begin || m_protector.Allows(from + begin, end - begin, false) ||
            !m_client->Load(source.vaddr, stage.data(), static_cast<uint32_t>(end - begin))) {
            std::memcpy(stage.data(), from + begin, end - begin); // May fault, so nothing is held here.
        }
        WriteStaged(to + begin, stage.data(), end - begin, met_closed);
	};
	const uint64_t head = PAGE - (reinterpret_cast<uintptr_t>(to) & PAGE_MASK); // To the first page's end.
	if (reinterpret_cast<uintptr_t>(to) - reinterpret_cast<uintptr_t>(from) >= size) {
		for (uint64_t begin = 0; begin < size;) {
			const uint64_t end = std::min(size, begin < head ? head : begin + PAGE);
			part(begin, end);
			begin = end;
		}
	} else {
		// The target begins inside of the source, so the last bytes go first.
		for (uint64_t end = size; end > 0;) {
			const uint64_t begin = end <= head ? 0 : head + (end - head - 1) / PAGE * PAGE;
			part(begin, end);
			end = begin;
		}
	}
	m_fast_ops.fetch_add(met_closed ? 1 : 0, std::memory_order_relaxed);
}

void OsGuestMemory::FastMemset(void* dst, uint8_t value, uint64_t size) {
	auto* const to = static_cast<uint8_t*>(dst);
	if (!m_config.vmem_fast_writes || m_client == nullptr || size == 0 || FindPlace(dst).left < size ||
	    m_protector.Allows(to, size, true)) {
		std::memset(dst, value, size);
		return;
	}
	alignas(32) std::array<uint8_t, PAGE> stage;
	stage.fill(value);
	bool           met_closed = false;
	const uint64_t head       = PAGE - (reinterpret_cast<uintptr_t>(to) & PAGE_MASK);
	for (uint64_t begin = 0; begin < size;) {
		const uint64_t end = std::min(size, begin < head ? head : begin + PAGE);
		WriteStaged(to + begin, stage.data(), end - begin, met_closed);
		begin = end;
	}
	m_fast_ops.fetch_add(met_closed ? 1 : 0, std::memory_order_relaxed);
}

VmemStats OsGuestMemory::GetStats() const {
	const ProtectStats protect = m_protector.GetStats();
	return {.hw_read_faults        = m_read_faults.load(std::memory_order_relaxed),
	        .hw_write_faults       = m_write_faults.load(std::memory_order_relaxed),
	        .loads_in_place        = m_loads.load(std::memory_order_relaxed),
	        .stores_in_place       = m_stores.load(std::memory_order_relaxed),
	        .fast_writes_ops       = m_fast_ops.load(std::memory_order_relaxed),
	        .fast_writes_bytes     = m_fast_bytes.load(std::memory_order_relaxed),
	        .fast_writes_gpu       = m_fast_gpu.load(std::memory_order_relaxed),
	        .fast_writes_hot_opens = m_fast_opens.load(std::memory_order_relaxed),
	        .fast_writes_fallbacks = m_fast_fallbacks.load(std::memory_order_relaxed),
	        .virtual_protect_calls = protect.virtual_protect_calls,
	        .pages_protected       = protect.pages_protected,
	        .late_close_asked      = protect.late_close_asked,
	        .late_close_made       = protect.late_close_made,
	        .late_close_waits      = protect.late_close_waits,
	        .protect_total_us      = protect.protect_time_us,
	        .fault_total_us        = static_cast<double>(m_fault_ns.load(std::memory_order_relaxed)) / 1e3};
}

} // namespace Kyty::GpuV2
