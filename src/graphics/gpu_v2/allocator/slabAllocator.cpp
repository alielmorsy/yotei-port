#include "graphics/gpu_v2/allocator/slabAllocator.h"

#include <algorithm>
#include <bit>
#include <utility>

namespace Kyty::GpuV2 {

namespace {

constexpr uint64_t CutPerFrame    = 8ull << 20u;
constexpr uint64_t MaxEmptySlabs  = 3;
constexpr uint32_t SparseShare    = 4; // Slabs in use for less than one part in so many are to get empty.
constexpr uint32_t NvidiaId       = 0x10de;
constexpr float    DevicePriority = 1.0f;
constexpr float    HostPriority   = 0.5f; // Also the driver's default.

constexpr VkDeviceSize LargeStep    = 64ull << 10u; // The driver rounds memory up to it anyway.
constexpr uint64_t     MaxKeptBytes = 256ull << 20u;
constexpr uint32_t     OwnListTries = 4;
constexpr VkDeviceSize LargeSlab    = TlsfHeap::MAX_SIZE; // For what takes up to half of it.

// Kept blocks that a frame uses again and again must not go, or every frame would wait for the driver.
constexpr std::chrono::milliseconds KeptIdle {5000};
constexpr std::chrono::milliseconds KeptIdleFull {250};
// Warmed slabs stay across startup and loading, not forever once unused in play.
constexpr std::chrono::seconds WarmKeptIdle {60};

// Of powers of two, as all of Vulkan's alignments are.
constexpr VkDeviceSize AlignUp(VkDeviceSize value, VkDeviceSize alignment) {
	return (value + alignment - 1) & ~(alignment - 1);
}

constexpr uint32_t AlignUp32(uint32_t value, uint32_t alignment) {
	return (value + alignment - 1) & ~(alignment - 1);
}

// By size in units: a list for each up to 63, and from there 32 for each power of two.
constexpr uint32_t ListOf(uint32_t size) {
	const uint32_t units = size / TlsfHeap::UNIT;
	const uint32_t shift = static_cast<uint32_t>(std::max(std::bit_width(units), 6)) - 6;
	return shift * 32 + (units >> shift);
}
// The first list in which every block has the size.
constexpr uint32_t ListFrom(uint32_t size) {
	const uint32_t units = size / TlsfHeap::UNIT;
	const uint32_t shift = static_cast<uint32_t>(std::max(std::bit_width(units), 6)) - 6;
	return ListOf(size + ((1u << shift) - 1) * TlsfHeap::UNIT);
}
static_assert(ListOf(63 * 64) == 63 && ListOf(64 * 64) == 64 && ListOf(65 * 64) == 64 && ListOf(66 * 64) == 65);
static_assert(ListFrom(64 * 64) == 64 && ListFrom(65 * 64) == 65);
static_assert(ListFrom(2 * TlsfHeap::MAX_SIZE) < 18 * 32); // As many as there are.

} // namespace

size_t PickEmptySlabToTrim(std::span<const EmptySlabInfo> slabs, uint32_t device_type, VkDeviceSize small_slab_size,
                           bool over_budget) noexcept {
	struct Bucket {
		uint32_t count      = 0;
		size_t   best_index = SIZE_MAX; // Largest eligible slab in this bucket.
	};
	// Slot VK_MAX_MEMORY_TYPES separates empty 64 MiB device slabs from smaller device slabs when not over budget.
	std::array<Bucket, VK_MAX_MEMORY_TYPES + 1> buckets {};
	const bool split_device = !over_budget && small_slab_size > 0 && small_slab_size < LargeSlab;
	for (size_t i = 0; i < slabs.size(); ++i) {
		const auto& slab = slabs[i];
		if (slab.type >= VK_MAX_MEMORY_TYPES) {
			continue;
		}
		const size_t slot =
		    split_device && slab.type == device_type && slab.size == LargeSlab ? VK_MAX_MEMORY_TYPES : slab.type;
		auto& bucket = buckets[slot];
		bucket.count++;
		bool may_go = false;
		if (!slab.warm_protected) {
			may_go = slab.idle >= KeptIdle;
		} else if (slab.host) {
			// Keep freshly preallocated host-texture blocks for 60 s from warming, even over budget.
			may_go = false;
		} else {
			may_go = over_budget && slab.idle >= KeptIdle;
		}
		if (may_go && (bucket.best_index == SIZE_MAX || slab.size > slabs[bucket.best_index].size ||
		               (slab.size == slabs[bucket.best_index].size && slab.idle > slabs[bucket.best_index].idle))) {
			bucket.best_index = i;
		}
	}
	const uint32_t keep_small_device =
	    split_device ? std::min<uint32_t>(4u, static_cast<uint32_t>(std::max<VkDeviceSize>(1, LargeSlab / small_slab_size)))
	                 : 2u;
	size_t found = SIZE_MAX;
	for (size_t slot = 0; slot < buckets.size(); ++slot) {
		const auto& bucket = buckets[slot];
		if (bucket.best_index == SIZE_MAX) {
			continue;
		}
		const uint32_t keep = over_budget                   ? 1u
		                      : slot == VK_MAX_MEMORY_TYPES ? 2u
		                      : slot == device_type         ? keep_small_device
		                                                    : static_cast<uint32_t>(MaxEmptySlabs);
		if (bucket.count <= keep) {
			continue;
		}
		const auto& candidate = slabs[bucket.best_index];
		const bool  better =
		    found == SIZE_MAX || candidate.size > slabs[found].size ||
		    (candidate.size == slabs[found].size && !candidate.host && slabs[found].host);
		if (better) {
			found = bucket.best_index;
		}
	}
	return found;
}

void TlsfHeap::Reset(uint32_t size, uint32_t granularity) {
	*this         = {};
	m_granularity = std::max(granularity, UNIT);
	m_nodes.reserve(256);
	Link(AddNode(0, size, NONE, NONE));
}

// The first list from `first` on that is not empty.
uint32_t TlsfHeap::FindList(uint32_t first) const {
	uint32_t row = first / 32;
	if (row >= ROWS) { // Behind the last list.
		return NONE;
	}
	uint32_t bits = m_list_bits[row] & (~0u << (first % 32));
	if (bits == 0) {
		const uint32_t rows = m_row_bits & (~0u << (row + 1));
		if (rows == 0) {
			return NONE;
		}
		row  = static_cast<uint32_t>(std::countr_zero(rows));
		bits = m_list_bits[row];
	}
	return row * 32 + static_cast<uint32_t>(std::countr_zero(bits));
}

// Both neighbours of a hole are in use, and all else in their granules is of their kind.
bool TlsfHeap::Fits(uint32_t hole, uint32_t size, uint32_t alignment, SlabContent content,
                    uint32_t& offset) const {
	const auto& node    = m_nodes[hole];
	const auto  differs = [&](uint32_t neighbour) {
		return neighbour != NONE && m_nodes[neighbour].content != static_cast<uint64_t>(content);
	};
	uint32_t begin = node.offset;
	uint32_t end   = node.offset + node.size;
	if (differs(node.before)) {
		begin = AlignUp32(begin, m_granularity);
	}
	if (differs(node.after)) {
		end &= ~(m_granularity - 1);
	}
	offset = AlignUp32(begin, alignment);
	return offset <= end && size <= end - offset;
}

uint32_t TlsfHeap::Search(uint32_t size, uint32_t alignment, SlabContent content, bool thorough,
                          uint32_t& offset) const {
	if (thorough) {
		for (uint32_t list = FindList(ListOf(size)); list != NONE; list = FindList(list + 1)) {
			for (uint32_t i = m_lists[list]; i != NONE; i = m_nodes[i].list_next) {
				if (Fits(i, size, alignment, content, offset)) {
					return i;
				}
			}
		}
		return NONE;
	}
	// What was freed last is at the front, often with just this size.
	const uint32_t own = ListOf(size);
	uint32_t       i   = (m_list_bits[own / 32] >> (own % 32) & 1u) != 0 ? m_lists[own] : NONE;
	for (uint32_t tries = 0; i != NONE && tries < OwnListTries; i = m_nodes[i].list_next, tries++) {
		if (Fits(i, size, alignment, content, offset)) {
			return i;
		}
	}
	// Large enough, and then large enough wherever it starts and whatever is beside it.
	const uint32_t spare = std::max(alignment, m_granularity) - UNIT + m_granularity - UNIT;
	for (const uint32_t first: {ListFrom(size), ListFrom(size + spare)}) {
		const uint32_t list = FindList(first);
		if (list == NONE) {
			return NONE;
		}
		if (Fits(m_lists[list], size, alignment, content, offset)) {
			return m_lists[list];
		}
	}
	return NONE;
}

uint32_t TlsfHeap::Allocate(uint32_t size, uint32_t alignment, SlabContent content, uint64_t serial,
                            bool thorough, uint32_t& out_offset) {
	alignment           = std::max(alignment, UNIT);
	const uint32_t node = Search(size, alignment, content, thorough, out_offset);
	if (node == NONE) {
		return NONE;
	}
	Unlink(node);
	const auto     hole = m_nodes[node]; // A copy: new nodes can move the others.
	const uint32_t end  = hole.offset + hole.size;
	if (out_offset != hole.offset) {
		Link(AddNode(hole.offset, out_offset - hole.offset, hole.before, node));
	}
	if (out_offset + size != end) {
		Link(AddNode(out_offset + size, end - out_offset - size, node, hole.after));
	}
	auto& taken   = m_nodes[node];
	taken.offset  = out_offset;
	taken.size    = size;
	taken.serial  = serial;
	taken.content = static_cast<uint64_t>(content);
	taken.owner   = 0;
	m_used += size;
	return node;
}

bool TlsfHeap::Free(uint32_t node, uint64_t serial) {
	if (node >= m_nodes.size() || serial == 0 || m_nodes[node].serial != serial) {
		return false;
	}
	m_used -= m_nodes[node].size;
	m_nodes[node].serial  = 0;
	m_nodes[node].content = static_cast<uint64_t>(SlabContent::Free);
	Absorb(node, m_nodes[node].before);
	Absorb(node, m_nodes[node].after);
	Link(node);
	return true;
}

// Between two neighbours, which then have it as theirs.
uint32_t TlsfHeap::AddNode(uint32_t offset, uint32_t size, uint32_t before, uint32_t after) {
	uint32_t node = m_spare;
	if (node != NONE) {
		m_spare = m_nodes[node].list_next;
	} else {
		node = static_cast<uint32_t>(m_nodes.size());
		m_nodes.emplace_back();
	}
	m_nodes[node] = {.offset = offset, .size = size, .before = before, .after = after};
	if (before != NONE) {
		m_nodes[before].after = node;
	}
	if (after != NONE) {
		m_nodes[after].before = node;
	}
	return node;
}

// Makes a free neighbour part of the node.
void TlsfHeap::Absorb(uint32_t node, uint32_t neighbour) {
	if (neighbour == NONE || m_nodes[neighbour].serial != 0) {
		return;
	}
	Unlink(neighbour);
	auto& into = m_nodes[node];
	auto& from = m_nodes[neighbour];
	if (into.before == neighbour) {
		into.offset = from.offset;
		into.before = from.before;
		if (from.before != NONE) {
			m_nodes[from.before].after = node;
		}
	} else {
		into.after = from.after;
		if (from.after != NONE) {
			m_nodes[from.after].before = node;
		}
	}
	into.size += from.size;
	from.list_next = m_spare;
	m_spare        = neighbour;
}

void TlsfHeap::Link(uint32_t node) {
	const uint32_t list = ListOf(m_nodes[node].size);
	const uint32_t bit  = 1u << (list % 32);
	const uint32_t next = (m_list_bits[list / 32] & bit) != 0 ? m_lists[list] : NONE; // Empty lists hold rubbish.
	m_nodes[node].list_prev = NONE;
	m_nodes[node].list_next = next;
	if (next != NONE) {
		m_nodes[next].list_prev = node;
	}
	m_lists[list] = node;
	m_list_bits[list / 32] |= bit;
	m_row_bits |= 1u << (list / 32);
}

void TlsfHeap::Unlink(uint32_t node) {
	const auto [prev, next] = std::pair {m_nodes[node].list_prev, m_nodes[node].list_next};
	if (next != NONE) {
		m_nodes[next].list_prev = prev;
	}
	if (prev != NONE) {
		m_nodes[prev].list_next = next;
		return;
	}
	const uint32_t list = ListOf(m_nodes[node].size);
	m_lists[list]       = next;
	if (next == NONE) {
		m_list_bits[list / 32] &= ~(1u << (list % 32));
		if (m_list_bits[list / 32] == 0) {
			m_row_bits &= ~(1u << (list / 32));
		}
	}
}

bool SlabAllocator::Initialize(VkDeviceContext& vk, const GpuV2Config& cfg, std::string* err, bool device_address,
                               SlabHooks hooks) {
	if (m_vk != nullptr || vk.Device() == VK_NULL_HANDLE) {
		if (err != nullptr) {
			*err = m_vk != nullptr ? "the slab allocator is already initialized"
			                       : "the slab allocator needs an initialized device";
		}
		return false;
	}
	const auto& limits    = vk.Properties().limits;
	m_vk                  = &vk;
	m_hooks               = std::move(hooks);
	m_device_address      = device_address;
	m_slab_size           = static_cast<VkDeviceSize>(std::clamp(cfg.device_block_mb, 4u, 64u)) << 20u;
	m_budget_override     = static_cast<uint64_t>(cfg.vram_budget_mb) << 20u;
	m_strict              = cfg.strict_budget_gc;
	m_granularity         = std::max(VkDeviceSize {1}, limits.bufferImageGranularity);
	m_stats        = {};
	m_warmup       = true;
	m_warmup_slabs = 0;
	m_kept_cut     = 0;
	m_last_trim    = {};
	return true;
}

void SlabAllocator::Shutdown() {
	if (m_vk == nullptr) {
		return;
	}
	for (const auto& slab: m_slabs) {
		if (slab.memory != VK_NULL_HANDLE) {
			FreeMemory(slab.memory, slab.type, slab.size);
		}
	}
	m_slabs.clear();
	m_kept.clear();
	m_serials.clear();
	m_small_bytes = {};
	m_draining    = VK_NULL_HANDLE;
	m_vk          = nullptr;
}

// Freeing also unmaps.
void SlabAllocator::FreeMemory(VkDeviceMemory memory, uint32_t type, VkDeviceSize size) const {
	const auto free = m_hooks.free != nullptr ? m_hooks.free : m_vk->Fn().vkFreeMemory;
	free(m_vk->Device(), memory, nullptr);
	if (m_hooks.on_memory) {
		m_hooks.on_memory(type, size, true, memory);
	}
}

VkMemoryPropertyFlags SlabAllocator::MemoryTypeProperties(uint32_t type) const {
	return m_vk != nullptr && type < m_vk->MemoryProperties().memoryTypeCount
	           ? m_vk->MemoryProperties().memoryTypes[type].propertyFlags
	           : 0;
}

bool SlabAllocator::IsHostType(uint32_t type) const {
	return (MemoryTypeProperties(type) & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0;
}

bool SlabAllocator::MakeMemory(VkDeviceSize size, uint32_t type, const VkMemoryDedicatedAllocateInfo* owner,
                               Slab& out) {
	const auto& fn      = m_vk->Fn();
	const bool  host    = IsHostType(type);
	const bool  visible = (MemoryTypeProperties(type) & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
	// When video memory runs short the driver moves what has the lowest priority out first.
	const VkMemoryPriorityAllocateInfoEXT priority {
	    .sType    = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT,
	    .pNext    = owner,
	    .priority = host ? HostPriority : DevicePriority};
	const void* next = m_vk->SupportsMemoryPriority() ? static_cast<const void*>(&priority) : owner;
	const VkMemoryAllocateFlagsInfo flags {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
	                                       .pNext = next,
	                                       .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
	const VkMemoryAllocateInfo info {.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                 .pNext           = m_device_address ? &flags : next,
	                                 .allocationSize  = size,
	                                 .memoryTypeIndex = type};
	const auto     allocate = m_hooks.allocate != nullptr ? m_hooks.allocate : fn.vkAllocateMemory;
	VkDeviceMemory memory   = VK_NULL_HANDLE;
	const auto     make     = [&] {
		{
			std::scoped_lock lock(m_mutex);
			(m_warmup ? m_stats.warmup_vk_allocs : m_stats.runtime_vk_allocs)++; // Failed ones cost time too.
		}
		return allocate(m_vk->Device(), &info, nullptr, &memory) == VK_SUCCESS;
	};
	if (!make() && (host || !GiveBackUnused() || !make())) {
		return false;
	}
	if (m_hooks.on_memory) {
		m_hooks.on_memory(type, size, false, memory);
	}
	void* mapped = nullptr;
	if (visible && fn.vkMapMemory(m_vk->Device(), memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
		FreeMemory(memory, type, size);
		return false;
	}
	out.memory = memory;
	out.size   = size;
	out.type   = type;
	out.host   = host;
	out.mapped = static_cast<uint8_t*>(mapped);
	out.idle_since = std::chrono::steady_clock::now();
	return true;
}

// The mutex is held.
uint32_t SlabAllocator::AddSlab(Slab&& slab) {
	slab.id          = ++m_next_slab_id;
	const auto place = std::ranges::find(m_slabs, VkDeviceMemory {VK_NULL_HANDLE}, &Slab::memory);
	const auto index = static_cast<uint32_t>(place - m_slabs.begin());
	if (place == m_slabs.end()) {
		m_slabs.push_back(std::move(slab));
	} else {
		*place = std::move(slab);
	}
	return index;
}

void SlabAllocator::Fill(const Slab& slab, uint32_t index, VkDeviceSize offset, uint64_t serial,
                         SlabAllocation& out) {
	out.memory       = slab.memory;
	out.offset       = offset;
	out.slab_index   = index;
	out.host_visible = slab.mapped != nullptr;
	out.memory_type  = slab.type;
	out.dedicated    = slab.large;
	out.mapped       = slab.mapped != nullptr ? slab.mapped + offset : nullptr;
	out.serial       = serial;
}

// The mutex is held, here and for the next two.
bool SlabAllocator::TakeFromSlabs(uint32_t type, VkDeviceSize slab_size, uint32_t size, uint32_t alignment,
                                  SlabContent content, bool only_dense, SlabAllocation& out) {
	// The fullest slabs first. Those hardly in use come after them, so that they get empty and can go, and the
	// empty ones last. What is meant for a small slab goes into a large one with room before new memory is made:
	// with only_dense not into one hardly in use or empty, unless that was made ahead and so costs nothing.
	m_candidates.clear();
	for (uint32_t i = 0; i < m_slabs.size(); i++) {
		const auto& slab = m_slabs[i];
		if (slab.memory == VK_NULL_HANDLE || slab.large || slab.type != type || slab.size < slab_size) {
			continue;
		}
		const auto used = slab.UsedBytes();
		if (slab.size - used < size) {
			continue;
		}
		const uint32_t tier = used == 0 ? 2 : used < slab.size / SparseShare ? 1 : 0;
		if (only_dense && slab.size != slab_size && tier != 0 && !slab.warm) {
			continue;
		}
		const uint32_t group = slab.memory == m_draining ? 6u : (slab.size == slab_size ? 0u : 3u) + tier;
		m_candidates.push_back({group, slab.size - used, i});
	}
	std::ranges::sort(m_candidates);
	for (auto first = m_candidates.begin(); first != m_candidates.end();) {
		const auto last = std::find_if(first, m_candidates.end(),
		                               [&](const Candidate& other) { return other.group != first->group; });
		// Quickly at first. The thorough search takes longer, but far less than new memory.
		for (const bool thorough: {false, true}) {
			for (auto at = first; at != last; ++at) {
				auto&    slab   = m_slabs[at->index];
				uint32_t offset = 0;
				out.node        = slab.heap.Allocate(size, alignment, content, m_serial + 1, thorough, offset);
				if (out.node != TlsfHeap::NONE) {
					slab.count++;
					Fill(slab, at->index, offset, ++m_serial, out);
					return true;
				}
			}
		}
		first = last;
	}
	return false;
}

void SlabAllocator::TakeLarge(uint32_t index, VkDeviceSize size, SlabAllocation& out) {
	auto& slab  = m_slabs[index];
	slab.serial = ++m_serial;
	slab.used   = size;
	Fill(slab, index, 0, slab.serial, out);
}

// The smallest that fits and is at most an eighth larger.
bool SlabAllocator::TakeKept(uint32_t type, VkDeviceSize size, SlabAllocation& out) {
	auto best = m_kept.end();
	for (auto it = m_kept.begin(); it != m_kept.end(); ++it) {
		const auto& slab = m_slabs[*it];
		if (slab.type == type && slab.size >= size && slab.size - size <= size / 8 &&
		    (best == m_kept.end() || slab.size <= m_slabs[*best].size)) {
			best = it;
		}
	}
	if (best == m_kept.end()) {
		return false;
	}
	const uint32_t index = *best;
	m_kept.erase(best);
	m_stats.recycled_large_hits++;
	m_stats.recycled_large_bytes += m_slabs[index].size;
	TakeLarge(index, size, out);
	return true;
}

// For when the driver has no more memory. False if there was nothing to give.
bool SlabAllocator::GiveBackUnused() {
	std::vector<Slab> unused;
	{
		std::scoped_lock lock(m_mutex);
		for (auto& slab: m_slabs) {
			if (slab.memory != VK_NULL_HANDLE && !slab.host && slab.UsedBytes() == 0) {
				unused.push_back(std::move(slab));
				slab = {};
				m_stats.trimmed_slabs++;
			}
		}
		m_kept.clear();
	}
	for (const auto& slab: unused) {
		FreeMemory(slab.memory, slab.type, slab.size);
	}
	return !unused.empty();
}

uint32_t SlabAllocator::FindMemoryType(uint32_t bits, SlabMemoryClass mem_class) const {
	if (m_vk == nullptr) {
		return UINT32_MAX;
	}
	const uint32_t usual = mem_class == SlabMemoryClass::DeviceLocal    ? m_vk->DeviceLocalMemType()
	                       : mem_class == SlabMemoryClass::HostDownload ? m_vk->HostCachedMemType()
	                                                                    : UINT32_MAX;
	if (usual != UINT32_MAX && (bits >> usual & 1u) != 0) [[likely]] {
		return usual;
	}
	const auto& memory = m_vk->MemoryProperties();
	uint32_t    best   = UINT32_MAX;
	int         score  = -1;
	for (uint32_t i = 0; i < memory.memoryTypeCount; i++) {
		const auto flags = memory.memoryTypes[i].propertyFlags;
		if ((bits >> i & 1u) == 0 || (flags & (VK_MEMORY_PROPERTY_PROTECTED_BIT |
		                                       VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD)) != 0) {
			continue;
		}
		const bool local    = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
		const bool visible  = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
		const bool coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
		const bool cached   = (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
		int        now      = -1;
		switch (mem_class) {
			case SlabMemoryClass::DeviceLocal: now = local ? 0 : -1; break;
			case SlabMemoryClass::Stream: now = visible && coherent ? (local ? 2 : 0) + (cached ? 0 : 1) : -1; break;
			case SlabMemoryClass::HostUpload: now = visible && coherent ? (local ? 0 : 2) + (cached ? 0 : 1) : -1; break;
			case SlabMemoryClass::HostDownload: now = visible ? (cached ? 4 : 0) + (local ? 0 : 2) + (coherent ? 1 : 0) : -1; break;
			case SlabMemoryClass::HostTexture: now = local ? -1 : (flags == 0 ? 1 : 0); break;
		}
		if (now > score) {
			score = now;
			best  = i;
		}
	}
	return best;
}

// With an owner the memory is for that image alone.
bool SlabAllocator::Allocate(const VkMemoryRequirements& requirements, uint32_t type, SlabContent content,
                             const VkMemoryDedicatedAllocateInfo* owner, SlabAllocation& out,
                             VkDeviceSize min_slab) {
	out = {};
	if (m_vk == nullptr || type == UINT32_MAX || requirements.size == 0 ||
	    requirements.size > UINT64_MAX - LargeStep) {
		return false;
	}
	const auto properties = MemoryTypeProperties(type);
	const bool visible    = (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
	const bool host       = IsHostType(type);
	// Whole atoms in mapped memory, so that flushing one allocation leaves its neighbours alone.
	const auto step      = std::max<VkDeviceSize>(TlsfHeap::UNIT, visible ? m_vk->NonCoherentAtomSize() : 1);
	const auto alignment = std::max(requirements.alignment, step);
	auto       size      = AlignUp(requirements.size, step);
	const bool large     = owner != nullptr || size > LargeSlab / 2 || alignment > LargeSlab;
	const bool little     = !host && size <= m_slab_size / 2 && alignment <= m_slab_size && min_slab <= m_slab_size;
	auto       slab_size  = little ? m_slab_size : LargeSlab;
	bool       only_dense = little && !FramesCome();
	if (large) {
		size = AlignUp(size, LargeStep);
	}
	const auto take = [&] {
		if (large) {
			return !host && owner == nullptr && TakeKept(type, size, out);
		}
		if (!TakeFromSlabs(type, slab_size, static_cast<uint32_t>(size), static_cast<uint32_t>(alignment), content,
		                   only_dense, out)) {
			return false;
		}
		out.little = little;
		m_small_bytes[type] += little ? size : 0;
		return true;
	};
	out.size = requirements.size;
	{
		std::scoped_lock lock(m_mutex);
		const bool       many = m_slabs.size() >= m_most_blocks; // Free places are used again.
		only_dense            = only_dense && !many;
		if (take()) {
			return true;
		}
		slab_size = many ? LargeSlab : slab_size;
	}
	Slab slab;
	if (!MakeMemory(large ? size : slab_size, type, owner, slab)) {
		if (std::exchange(only_dense, false)) {
			std::scoped_lock lock(m_mutex);
			if (take()) {
				return true;
			}
		}
		out = {};
		return false;
	}
	slab.large = large;
	slab.owned = owner != nullptr;
	if (!large) {
		slab.heap.Reset(static_cast<uint32_t>(slab_size), static_cast<uint32_t>(m_granularity));
	}
	std::scoped_lock lock(m_mutex);
	const auto       index = AddSlab(std::move(slab));
	if (large) {
		TakeLarge(index, size, out);
		return true;
	}
	return take(); // Maybe from another slab, if one got room meanwhile.
}

bool SlabAllocator::AllocateRequirements(const VkMemoryRequirements& requirements, SlabMemoryClass mem_class,
                                         SlabContent content, const VkMemoryDedicatedAllocateInfo* dedicated,
                                         SlabAllocation& out, VkDeviceSize min_slab) {
	const auto type = FindMemoryType(requirements.memoryTypeBits, mem_class);
	const auto size = out.size;
	if (Allocate(requirements, type, content, dedicated, out, min_slab)) {
		out.size = requirements.size;
		return true;
	}
	// The mappable part of device memory can be 256 MiB only.
	out.size = size;
	return mem_class == SlabMemoryClass::Stream &&
	       Allocate(requirements, FindMemoryType(requirements.memoryTypeBits, SlabMemoryClass::HostUpload),
	                content, dedicated, out, min_slab);
}

bool SlabAllocator::Warmup(uint32_t type, uint32_t count, VkDeviceSize slab_bytes) {
	for (uint32_t i = 0; i < count; i++) {
		Slab slab;
		if (m_vk == nullptr || !MakeMemory(slab_bytes, type, nullptr, slab)) {
			return false;
		}
		slab.warm       = true;
		slab.warm_until = slab.idle_since + WarmKeptIdle;
		slab.heap.Reset(static_cast<uint32_t>(slab_bytes), static_cast<uint32_t>(m_granularity));
		std::scoped_lock lock(m_mutex);
		(void)AddSlab(std::move(slab));
	}
	return true;
}

bool SlabAllocator::WarmupSlabs(uint32_t device_slab_count, std::string* err) {
	for (uint32_t i = 0; i < device_slab_count; i++) {
		Slab slab;
		if (m_vk == nullptr || !MakeMemory(m_slab_size, m_vk->DeviceLocalMemType(), nullptr, slab)) {
			if (err != nullptr) {
				*err = "no memory for slab " + std::to_string(i + 1) + " of " + std::to_string(device_slab_count);
			}
			return false;
		}
		slab.heap.Reset(static_cast<uint32_t>(m_slab_size), static_cast<uint32_t>(m_granularity));
		std::scoped_lock lock(m_mutex);
		(void)AddSlab(std::move(slab));
		m_warmup_slabs++;
	}
	return true;
}

void SlabAllocator::EndWarmup() {
	std::scoped_lock lock(m_mutex);
	m_warmup = false;
}

bool SlabAllocator::AllocateDevice(VkDeviceSize size, VkDeviceSize alignment, SlabAllocation& out) {
	// For a buffer or an image, so whole granules. An alignment of 0 means none.
	if (m_vk == nullptr || size > UINT64_MAX - m_granularity) {
		out = {};
		return false;
	}
	if (!Allocate({.size           = AlignUp(size, m_granularity),
	               .alignment      = std::max(alignment, m_granularity),
	               .memoryTypeBits = UINT32_MAX},
	              m_vk->DeviceLocalMemType(), SlabContent::Linear, nullptr, out)) {
		return false;
	}
	out.size = size;
	return true;
}

void SlabAllocator::FreeDevice(const SlabAllocation& alloc) {
	Slab unused;
	{
		std::scoped_lock lock(m_mutex);
		if (alloc.serial == 0 || alloc.slab_index >= m_slabs.size()) {
			return;
		}
		auto& slab = m_slabs[alloc.slab_index];
		if (!slab.large) {
			const auto used = slab.heap.UsedBytes();
			if (!slab.heap.Free(alloc.node, alloc.serial)) {
				return;
			}
			if (alloc.little) {
				m_small_bytes[slab.type] -= used - slab.heap.UsedBytes();
			}
			if (--slab.count == 0) {
				slab.idle_since = std::chrono::steady_clock::now();
			}
			return;
		}
		if (slab.serial != alloc.serial) {
			return;
		}
		slab.serial   = 0;
		slab.used     = 0;
		uint64_t kept = slab.size;
		for (const uint32_t index: m_kept) {
			kept += m_slabs[index].size;
		}
		if (!slab.host && !slab.owned && kept <= MaxKeptBytes) {
			slab.idle_since = std::chrono::steady_clock::now();
			m_kept.push_back(alloc.slab_index);
			return;
		}
		unused = std::move(slab);
		slab   = {};
	}
	FreeMemory(unused.memory, unused.type, unused.size);
}

bool SlabAllocator::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host_cached,
                                 VkBuffer& out_buf, SlabAllocation& out_alloc) {
	out_buf   = VK_NULL_HANDLE;
	out_alloc = {};
	if (m_vk == nullptr || size == 0) {
		return false;
	}
	const auto&              fn       = m_vk->Fn();
	const auto&              families = m_vk->UniqueFamilies();
	const VkBufferCreateInfo info {
	    .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	    .size        = size,
	    .usage       = usage,
	    .sharingMode = families.size() > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
	    .queueFamilyIndexCount = static_cast<uint32_t>(families.size()),
	    .pQueueFamilyIndices   = families.data()};
	VkBuffer buffer = VK_NULL_HANDLE;
	if (fn.vkCreateBuffer(m_vk->Device(), &info, nullptr, &buffer) != VK_SUCCESS) {
		return false;
	}
	VkMemoryRequirements requirements {};
	fn.vkGetBufferMemoryRequirements(m_vk->Device(), buffer, &requirements);
	SlabAllocation alloc;
	if (!Allocate(requirements,
	              FindMemoryType(requirements.memoryTypeBits,
	                             host_cached ? SlabMemoryClass::HostDownload : SlabMemoryClass::DeviceLocal),
	              SlabContent::Linear, nullptr, alloc) ||
	    fn.vkBindBufferMemory(m_vk->Device(), buffer, alloc.memory, alloc.offset) != VK_SUCCESS) {
		DestroyBuffer(buffer, alloc);
		return false;
	}
	out_buf   = buffer;
	out_alloc = alloc;
	return true;
}

void SlabAllocator::DestroyBuffer(VkBuffer buf, const SlabAllocation& alloc) {
	if (m_vk != nullptr) {
		m_vk->Fn().vkDestroyBuffer(m_vk->Device(), buf, nullptr);
		FreeDevice(alloc);
	}
}

bool SlabAllocator::CreateImage2D(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage,
                                  VkImage& out_img, SlabAllocation& out_alloc) {
	out_img   = VK_NULL_HANDLE;
	out_alloc = {};
	if (m_vk == nullptr || width == 0 || height == 0) {
		return false;
	}
	const auto&             fn       = m_vk->Fn();
	const auto&             families = m_vk->UniqueFamilies();
	const VkImageCreateInfo info {
	    .sType       = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
	    .imageType   = VK_IMAGE_TYPE_2D,
	    .format      = format,
	    .extent      = {width, height, 1},
	    .mipLevels   = 1,
	    .arrayLayers = 1,
	    .samples     = VK_SAMPLE_COUNT_1_BIT,
	    .tiling      = VK_IMAGE_TILING_OPTIMAL,
	    .usage       = usage,
	    .sharingMode = families.size() > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
	    .queueFamilyIndexCount = static_cast<uint32_t>(families.size()),
	    .pQueueFamilyIndices   = families.data(),
	    .initialLayout         = VK_IMAGE_LAYOUT_UNDEFINED};
	VkImage image = VK_NULL_HANDLE;
	if (fn.vkCreateImage(m_vk->Device(), &info, nullptr, &image) != VK_SUCCESS) {
		return false;
	}
	VkMemoryDedicatedRequirements own {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
	VkMemoryRequirements2         requirements {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &own};
	const VkImageMemoryRequirementsInfo2 query {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
	                                            .image = image};
	fn.vkGetImageMemoryRequirements2(m_vk->Device(), &query, &requirements);
	// NVIDIA's driver prefers memory of their own for images from 2 MB on, but on an RTX 3070 Ti they are as
	// fast in a slab.
	const bool dedicated =
	    own.requiresDedicatedAllocation == VK_TRUE ||
	    (own.prefersDedicatedAllocation == VK_TRUE && m_vk->Properties().vendorID != NvidiaId);
	const VkMemoryDedicatedAllocateInfo owner {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
	                                           .image = image};
	SlabAllocation                      alloc;
	if (!Allocate(requirements.memoryRequirements,
	              FindMemoryType(requirements.memoryRequirements.memoryTypeBits, SlabMemoryClass::DeviceLocal),
	              SlabContent::Optimal, dedicated ? &owner : nullptr, alloc) ||
	    fn.vkBindImageMemory(m_vk->Device(), image, alloc.memory, alloc.offset) != VK_SUCCESS) {
		DestroyImage(image, alloc);
		return false;
	}
	out_img   = image;
	out_alloc = alloc;
	return true;
}

void SlabAllocator::DestroyImage(VkImage img, const SlabAllocation& alloc) {
	if (m_vk != nullptr) {
		m_vk->Fn().vkDestroyImage(m_vk->Device(), img, nullptr);
		FreeDevice(alloc);
	}
}

bool SlabAllocator::HostRange(const SlabAllocation& alloc, VkDeviceSize offset, VkDeviceSize size,
                              VkMappedMemoryRange& range) const {
	if (m_vk == nullptr || !alloc.host_visible || size == 0 || offset >= alloc.size ||
	    (MemoryTypeProperties(alloc.memory_type) & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) {
		return false;
	}
	// The end stays in the memory and off the neighbours: both are cut in whole atoms.
	const auto atom  = m_vk->NonCoherentAtomSize();
	const auto begin = (alloc.offset + offset) & ~(atom - 1);
	const auto end   = AlignUp(alloc.offset + offset + std::min(size, alloc.size - offset), atom);
	range            = {.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
	                    .memory = alloc.memory,
	                    .offset = begin,
	                    .size   = end - begin};
	return true;
}

void SlabAllocator::InvalidateHostRange(const SlabAllocation& alloc, VkDeviceSize offset,
                                        VkDeviceSize size) const {
	if (VkMappedMemoryRange range {}; HostRange(alloc, offset, size, range)) {
		m_vk->Fn().vkInvalidateMappedMemoryRanges(m_vk->Device(), 1, &range);
	}
}

void SlabAllocator::FlushHostRange(const SlabAllocation& alloc, VkDeviceSize offset, VkDeviceSize size) const {
	if (VkMappedMemoryRange range {}; HostRange(alloc, offset, size, range)) {
		m_vk->Fn().vkFlushMappedMemoryRanges(m_vk->Device(), 1, &range);
	}
}

void SlabAllocator::RunBudgetGc(uint64_t current_usage_bytes) {
	if (m_vk == nullptr) {
		return;
	}
	const uint64_t budget = m_budget_override != 0 ? m_budget_override : m_vk->VramBudgetBytes();
	const auto     now    = std::chrono::steady_clock::now();
	Slab unused;
	{
		std::scoped_lock lock(m_mutex);
		uint64_t         slack = 0;
		uint64_t         slabs = 0;
		uint64_t         empty = 0;
		Slab*            last  = nullptr;
		for (auto& slab: m_slabs) {
			if (slab.memory == VK_NULL_HANDLE || slab.host) {
				continue;
			}
			slack += slab.size - slab.UsedBytes();
			if (slab.large) {
				continue;
			}
			slabs++;
			if (slab.UsedBytes() == 0) {
				empty++;
				last = &slab;
			}
		}
		// Holes in slabs seldom give one back, so without the strict collection they do not count as used.
		const uint64_t usage = current_usage_bytes - (m_strict ? 0 : std::min(current_usage_bytes, slack));
		const bool     full  = budget != 0 && usage > budget;

		// A cut at once would free slabs that are made again soon, whenever the usage crosses the budget.
		const uint64_t most    = MaxEmptySlabs * m_slab_size;
		m_kept_cut             = full ? std::min(m_kept_cut + CutPerFrame, most)
		                              : m_kept_cut - std::min(m_kept_cut, CutPerFrame);
		const uint64_t limit   = most - m_kept_cut;
		// Not the last one: the next buffer or image would make it anew.
		const uint64_t max_empty = std::max<uint64_t>((limit + m_slab_size - 1) / m_slab_size, 1);
		const auto     pause     = std::chrono::milliseconds(full && m_strict ? 50 : 250);
		if (now - m_last_trim < pause) {
			return;
		}
		if (!m_kept.empty() && now - m_slabs[m_kept.front()].idle_since >= (full ? KeptIdleFull : KeptIdle)) {
			last = &m_slabs[m_kept.front()];
			m_kept.erase(m_kept.begin());
		} else if (empty <= max_empty || (!full && slabs <= m_warmup_slabs)) {
			return;
		}
		unused      = std::move(*last);
		*last       = {};
		m_last_trim = now;
		m_stats.trimmed_slabs++;
	}
	FreeMemory(unused.memory, unused.type, unused.size);
}

void SlabAllocator::TrimOne(bool over_budget) {
	if (m_vk == nullptr) {
		return;
	}
	const auto now = std::chrono::steady_clock::now();
	Slab       unused;
	{
		std::scoped_lock lock(m_mutex);
		// The card stands still for each free, and a full one may stay full for a whole scene.
		const bool hurry = over_budget && !FramesCome();
		if (now - m_last_trim < std::chrono::milliseconds(hurry && m_strict ? 50 : 250)) {
			return;
		}
		Slab* found = nullptr;
		if (!m_kept.empty() && now - m_slabs[m_kept.front()].idle_since >= (hurry ? KeptIdleFull : KeptIdle)) {
			found = &m_slabs[m_kept.front()];
			m_kept.erase(m_kept.begin());
		} else {
			std::vector<EmptySlabInfo> infos;
			std::vector<size_t>        indices;
			for (size_t i = 0; i < m_slabs.size(); ++i) {
				const auto& slab = m_slabs[i];
				if (slab.memory == VK_NULL_HANDLE || slab.large || slab.UsedBytes() != 0) {
					continue;
				}
				infos.push_back({.type           = slab.type,
				                 .size           = slab.size,
				                 .host           = slab.host,
				                 .warm_protected = slab.warm && now < slab.warm_until,
				                 .idle = std::chrono::duration_cast<std::chrono::milliseconds>(now - slab.idle_since)});
				indices.push_back(i);
			}
			if (const size_t pick =
			        PickEmptySlabToTrim(infos, m_vk->DeviceLocalMemType(), m_slab_size, over_budget);
			    pick != SIZE_MAX) {
				found = &m_slabs[indices[pick]];
			}
		}
		if (found == nullptr) {
			return;
		}
		unused      = std::move(*found);
		*found      = {};
		m_last_trim = now;
		m_stats.trimmed_slabs++;
	}
	FreeMemory(unused.memory, unused.type, unused.size);
}

uint32_t SlabAllocator::BlockCount() const {
	std::scoped_lock lock(m_mutex);
	return static_cast<uint32_t>(std::ranges::count_if(
	    m_slabs, [](const Slab& slab) { return slab.memory != VK_NULL_HANDLE; }));
}

void SlabAllocator::QueryHeapStats(std::array<SlabHeapStats, VK_MAX_MEMORY_HEAPS>& heaps) const {
	heaps = {};
	std::scoped_lock lock(m_mutex);
	for (const auto& slab: m_slabs) {
		if (slab.memory == VK_NULL_HANDLE) {
			continue;
		}
		auto& heap = heaps[m_vk->MemoryProperties().memoryTypes[slab.type].heapIndex];
		heap.block_count++;
		heap.block_bytes += slab.size;
		heap.active_bytes += slab.UsedBytes();
		heap.alloc_count += slab.large ? (slab.serial != 0 ? 1u : 0u) : slab.count;
	}
}

SlabHeapStats SlabAllocator::QuerySharedStats(uint32_t type) const {
	SlabHeapStats    stats;
	std::scoped_lock lock(m_mutex);
	for (const auto& slab: m_slabs) {
		if (slab.memory != VK_NULL_HANDLE && !slab.large && slab.type == type) {
			stats.block_count++;
			stats.alloc_count += slab.count;
			stats.active_bytes += slab.UsedBytes();
			stats.block_bytes += slab.size;
		}
	}
	stats.small_bytes = type < m_small_bytes.size() ? m_small_bytes[type] : 0;
	return stats;
}

void SlabAllocator::NoteFrame() noexcept {
	m_last_frame.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
}

bool SlabAllocator::FramesCome() const noexcept {
	const std::chrono::steady_clock::duration last(m_last_frame.load(std::memory_order_relaxed));
	return last.count() != 0 && std::chrono::steady_clock::now().time_since_epoch() - last < std::chrono::milliseconds(200);
}

std::vector<LooseSlab> SlabAllocator::ListLoose() const {
	std::vector<LooseSlab> found;
	std::scoped_lock       lock(m_mutex);
	for (const auto& slab: m_slabs) {
		const auto used = slab.UsedBytes();
		if (slab.memory != VK_NULL_HANDLE && !slab.host && !slab.large && used != 0 &&
		    slab.size - used > slab.size / 4) {
			auto& loose = found.emplace_back();
			loose.memory = slab.memory;
			loose.id     = slab.id;
			loose.size   = slab.size;
			loose.used   = used;
			slab.heap.ForEachUsed(
			    [&](uint32_t, SlabContent, uint64_t, uint64_t owner) { loose.owners.push_back(owner); });
		}
	}
	return found;
}

void SlabAllocator::SetOwner(const SlabAllocation& alloc, uint64_t owner) {
	std::scoped_lock lock(m_mutex);
	if (alloc.serial != 0 && !alloc.dedicated && alloc.slab_index < m_slabs.size()) {
		m_slabs[alloc.slab_index].heap.SetOwner(alloc.node, alloc.serial, owner);
	}
}

void SlabAllocator::Drain(VkDeviceMemory memory) {
	std::scoped_lock lock(m_mutex);
	m_draining = memory;
}

bool SlabAllocator::HasRoom(VkDeviceSize size, VkDeviceSize alignment) {
	if (m_vk == nullptr || size == 0 || size > LargeSlab / 2) {
		return false;
	}
	SlabAllocation   place;
	std::scoped_lock lock(m_mutex);
	// Takes the place that Allocate would, and gives it back.
	if (!TakeFromSlabs(m_vk->DeviceLocalMemType(), size <= m_slab_size / 2 ? m_slab_size : LargeSlab,
	                   static_cast<uint32_t>(AlignUp(size, TlsfHeap::UNIT)), static_cast<uint32_t>(alignment),
	                   SlabContent::Linear, false, place)) {
		return false;
	}
	const auto from = m_draining != VK_NULL_HANDLE
	                      ? std::ranges::find(m_slabs, m_draining, &Slab::memory)
	                      : m_slabs.end();
	auto&      slab = m_slabs[place.slab_index];
	const bool good = CanReuseSlabForDrain(slab.memory == m_draining, slab.count, slab.size,
	                                       from != m_slabs.end() ? from->size : 0);
	(void)slab.heap.Free(place.node, place.serial);
	slab.count--;
	return good;
}

SlabLoose SlabAllocator::QueryLoose() {
	SlabLoose        found;
	std::scoped_lock lock(m_mutex);
	const auto       now  = std::chrono::steady_clock::now();
	const auto       then = [&](std::chrono::seconds ago) { // The last serial given out by then.
		uint64_t serial = 0;
		for (const auto& [time, last]: m_serials) {
			serial = now - time >= ago ? last : serial;
		}
		return serial;
	};
	while (m_serials.size() > 1 && now - m_serials[1].first >= std::chrono::seconds(60)) {
		m_serials.pop_front();
	}
	const uint64_t ten = then(std::chrono::seconds(10)), minute = then(std::chrono::seconds(60));
	m_serials.emplace_back(now, m_serial);
	for (const auto& slab: m_slabs) {
		const auto used = slab.UsedBytes();
		if (slab.memory == VK_NULL_HANDLE || slab.host || slab.large || used == 0 ||
		    slab.size - used <= slab.size / 4) {
			continue;
		}
		found.blocks++;
		found.bytes += slab.size;
		slab.heap.ForEachUsed([&](uint32_t size, SlabContent content, uint64_t serial, uint64_t owner) {
			// What the host puts into a block itself counts as optimal whatever it is, so its owner tells.
			const bool linear = owner != 0 ? owner >> 32u == 1u : content == SlabContent::Linear;
			auto&      kind   = linear ? found.linear : found.optimal;
			kind.count++;
			kind.bytes += size;
			kind.by_size[size <= 1u << 20u ? 0 : size <= 8u << 20u ? 1 : 2] += size;
			kind.by_age[serial > ten ? 0 : serial > minute ? 1 : 2] += size;
		});
	}
	return found;
}

SlabHoles SlabAllocator::QueryHoles(bool host) const {
	SlabHoles        found;
	std::scoped_lock lock(m_mutex);
	for (const auto& slab: m_slabs) {
		if (slab.memory == VK_NULL_HANDLE || slab.host != host) {
			continue;
		}
		const auto used = slab.UsedBytes();
		const auto hole = slab.size - used;
		if (slab.large) {
			(used == 0 ? found.kept : found.oversize) += hole;
			found.kept_blocks += used == 0 ? 1 : 0;
		} else if (used == 0) {
			found.empty += hole;
			found.empty_blocks++;
		} else {
			auto& shared = slab.size == m_slab_size ? found.little : found.large;
			shared.blocks++;
			shared.holes += hole;
			shared.loose += hole > slab.size / 4 ? hole : 0;
		}
	}
	return found;
}

SlabStats SlabAllocator::GetStats() const {
	std::scoped_lock lock(m_mutex);
	auto             stats = m_stats;
	for (const auto& slab: m_slabs) {
		if (slab.memory == VK_NULL_HANDLE) {
			continue;
		}
		if (slab.host) {
			stats.host_bytes += slab.size;
			stats.host_active_bytes += slab.UsedBytes();
			continue;
		}
		stats.slab_bytes += slab.size;
		stats.active_bytes += slab.UsedBytes();
		stats.kept_slabs += slab.UsedBytes() == 0 ? 1 : 0;
	}
	stats.slack_bytes = stats.slab_bytes - stats.active_bytes;
	return stats;
}

} // namespace Kyty::GpuV2
