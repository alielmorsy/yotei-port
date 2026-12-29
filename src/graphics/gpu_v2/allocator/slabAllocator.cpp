#include "graphics/gpu_v2/allocator/slabAllocator.h"

#include <algorithm>
#include <iterator>
#include <utility>

namespace Kyty::GpuV2 {

namespace {

constexpr uint64_t CutPerFrame   = 8ull << 20u;
constexpr uint64_t MaxEmptySlabs = 3;
constexpr uint32_t NvidiaId      = 0x10de;

// Of powers of two, as all of Vulkan's alignments are.
constexpr VkDeviceSize AlignUp(VkDeviceSize value, VkDeviceSize alignment) {
	return (value + alignment - 1) & ~(alignment - 1);
}

} // namespace

bool SlabAllocator::Initialize(VkDeviceContext& vk, const GpuV2Config& cfg, std::string* err) {
	if (m_vk != nullptr || vk.Device() == VK_NULL_HANDLE) {
		if (err != nullptr) {
			*err = m_vk != nullptr ? "the slab allocator is already initialized"
			                       : "the slab allocator needs an initialized device";
		}
		return false;
	}
	const auto& limits    = vk.Properties().limits;
	m_vk                  = &vk;
	m_slab_size           = static_cast<VkDeviceSize>(std::clamp(cfg.device_block_mb, 4u, 64u)) << 20u;
	m_budget_override     = static_cast<uint64_t>(cfg.vram_budget_mb) << 20u;
	m_strict              = cfg.strict_budget_gc;
	m_allow_full_kept_cut = cfg.allow_full_kept_cut;
	// Whole pages of it for everything, so that buffers and images can share a slab, and so that flushing one
	// allocation leaves its neighbours alone.
	m_granularity  = std::max({VkDeviceSize {1}, limits.bufferImageGranularity, limits.nonCoherentAtomSize});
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
		FreeMemory(slab.memory);
	}
	m_slabs.clear();
	m_vk = nullptr;
}

// Freeing also unmaps. Null is allowed.
void SlabAllocator::FreeMemory(VkDeviceMemory memory) const {
	m_vk->Fn().vkFreeMemory(m_vk->Device(), memory, nullptr);
}

bool SlabAllocator::MakeMemory(VkDeviceSize size, uint32_t type, bool host,
                               const VkMemoryDedicatedAllocateInfo* owner, Slab& out) {
	const auto&                fn = m_vk->Fn();
	const VkMemoryAllocateInfo info {.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                 .pNext           = owner,
	                                 .allocationSize  = size,
	                                 .memoryTypeIndex = type};
	{
		std::scoped_lock lock(m_mutex);
		(m_warmup ? m_stats.warmup_vk_allocs : m_stats.runtime_vk_allocs)++; // Failed ones cost time too.
	}
	VkDeviceMemory memory = VK_NULL_HANDLE;
	if (fn.vkAllocateMemory(m_vk->Device(), &info, nullptr, &memory) != VK_SUCCESS) {
		return false;
	}
	void* mapped = nullptr;
	if (host && fn.vkMapMemory(m_vk->Device(), memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
		FreeMemory(memory);
		return false;
	}
	out.memory = memory;
	out.size   = size;
	out.type   = type;
	out.host   = host;
	out.mapped = static_cast<uint8_t*>(mapped);
	out.free   = {{0, size}};
	return true;
}

// The mutex is held.
uint32_t SlabAllocator::AddSlab(Slab&& slab) {
	const auto place = std::ranges::find(m_slabs, VkDeviceMemory {VK_NULL_HANDLE}, &Slab::memory);
	const auto index = static_cast<uint32_t>(place - m_slabs.begin());
	if (place == m_slabs.end()) {
		m_slabs.push_back(std::move(slab));
	} else {
		*place = std::move(slab);
	}
	return index;
}

bool SlabAllocator::TakeFrom(Slab& slab, uint32_t index, VkDeviceSize size, VkDeviceSize alignment,
                             VkDeviceSize asked, SlabAllocation& out) {
	for (auto it = slab.free.begin(); it != slab.free.end(); ++it) {
		const auto [hole, hole_size] = *it;
		const auto offset            = AlignUp(hole, alignment);
		const auto end               = hole + hole_size;
		if (offset > end || size > end - offset) {
			continue;
		}
		slab.free.erase(it);
		if (offset != hole) {
			slab.free.emplace(hole, offset - hole);
		}
		if (offset + size != end) {
			slab.free.emplace(offset + size, end - offset - size);
		}
		slab.used.emplace(offset, size);
		out = {.memory       = slab.memory,
		       .offset       = offset,
		       .size         = asked,
		       .slab_index   = index,
		       .host_visible = slab.host,
		       .mapped       = slab.mapped != nullptr ? slab.mapped + offset : nullptr};
		return true;
	}
	return false;
}

uint32_t SlabAllocator::PickType(uint32_t bits, bool host) const {
	const uint32_t usual = host ? m_vk->HostCachedMemType() : m_vk->DeviceLocalMemType();
	if ((bits >> usual & 1u) != 0) [[likely]] {
		return usual;
	}
	if (!host) { // Host memory must be of the one type, as flushes go by it.
		const auto& memory = m_vk->MemoryProperties();
		for (uint32_t i = 0; i < memory.memoryTypeCount; i++) {
			const auto flags = memory.memoryTypes[i].propertyFlags;
			if ((bits >> i & 1u) != 0 && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 &&
			    (flags & VK_MEMORY_PROPERTY_PROTECTED_BIT) == 0) {
				return i;
			}
		}
	}
	return UINT32_MAX;
}

bool SlabAllocator::Allocate(const VkMemoryRequirements& requirements, bool host, bool dedicated,
                             const VkMemoryDedicatedAllocateInfo* owner, SlabAllocation& out) {
	out                 = {};
	const uint32_t type = m_vk != nullptr ? PickType(requirements.memoryTypeBits, host) : UINT32_MAX;
	if (type == UINT32_MAX || requirements.size == 0 || requirements.size > UINT64_MAX - m_granularity) {
		return false;
	}
	const auto alignment = std::max(requirements.alignment, m_granularity);
	const auto size      = AlignUp(requirements.size, m_granularity);
	dedicated            = dedicated || size > m_slab_size / 2 || alignment > m_slab_size;
	if (!dedicated) {
		std::scoped_lock lock(m_mutex);
		for (uint32_t i = 0; i < m_slabs.size(); i++) { // In order, so that the last ones get empty.
			auto& slab = m_slabs[i];
			if (slab.memory != VK_NULL_HANDLE && !slab.dedicated && slab.host == host && slab.type == type &&
			    TakeFrom(slab, i, size, alignment, requirements.size, out)) {
				return true;
			}
		}
	}
	Slab slab;
	if (!MakeMemory(dedicated ? size : m_slab_size, type, host, dedicated ? owner : nullptr, slab)) {
		return false;
	}
	slab.dedicated = dedicated;
	std::scoped_lock lock(m_mutex);
	const auto       index = AddSlab(std::move(slab));
	return TakeFrom(m_slabs[index], index, size, alignment, requirements.size, out);
}

bool SlabAllocator::WarmupSlabs(uint32_t device_slab_count, std::string* err) {
	for (uint32_t i = 0; i < device_slab_count; i++) {
		Slab slab;
		if (m_vk == nullptr || !MakeMemory(m_slab_size, m_vk->DeviceLocalMemType(), false, nullptr, slab)) {
			if (err != nullptr) {
				*err = "no memory for slab " + std::to_string(i + 1) + " of " + std::to_string(device_slab_count);
			}
			return false;
		}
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
	// An alignment of 0 means none.
	return Allocate({.size = size, .alignment = alignment, .memoryTypeBits = UINT32_MAX}, false, false, nullptr,
	                out);
}

void SlabAllocator::FreeDevice(const SlabAllocation& alloc) {
	VkDeviceMemory unused = VK_NULL_HANDLE;
	{
		std::scoped_lock lock(m_mutex);
		if (!alloc.Valid() || alloc.slab_index >= m_slabs.size() ||
		    m_slabs[alloc.slab_index].memory != alloc.memory) {
			return;
		}
		auto&      slab = m_slabs[alloc.slab_index];
		const auto used = slab.used.find(alloc.offset);
		if (used == slab.used.end()) {
			return;
		}
		if (slab.dedicated) {
			unused = slab.memory;
			slab   = {};
		} else {
			auto offset = used->first;
			auto size   = used->second;
			slab.used.erase(used);
			auto next = slab.free.lower_bound(offset);
			if (next != slab.free.end() && next->first == offset + size) {
				size += next->second;
				next = slab.free.erase(next);
			}
			if (next != slab.free.begin()) {
				if (const auto before = std::prev(next); before->first + before->second == offset) {
					offset = before->first;
					size += before->second;
					slab.free.erase(before);
				}
			}
			slab.free.emplace(offset, size);
		}
	}
	if (unused != VK_NULL_HANDLE) {
		FreeMemory(unused);
	}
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
	if (!Allocate(requirements, host_cached, false, nullptr, alloc) ||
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
	if (!Allocate(requirements.memoryRequirements, false, dedicated, &owner, alloc) ||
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
	    (m_vk->MemoryProperties().memoryTypes[m_vk->HostCachedMemType()].propertyFlags &
	     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) {
		return false;
	}
	// The end stays in the memory and off the neighbours: both are cut in whole granules.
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
	VkDeviceMemory unused = VK_NULL_HANDLE;
	{
		std::scoped_lock lock(m_mutex);
		uint64_t         slack = 0;
		uint64_t         slabs = 0;
		uint64_t         empty = 0;
		Slab*            last  = nullptr;
		for (auto& slab: m_slabs) {
			if (slab.memory == VK_NULL_HANDLE || slab.host || slab.dedicated) {
				continue;
			}
			slabs++;
			for (const auto& [offset, size]: slab.free) {
				slack += size;
			}
			if (slab.used.empty()) {
				empty++;
				last = &slab;
			}
		}
		// Holes in slabs seldom give one back, so without the strict collection they do not count as used.
		const uint64_t usage = current_usage_bytes - (m_strict ? 0 : std::min(current_usage_bytes, slack));
		const bool     full  = budget != 0 && usage > budget;

		// A cut at once would free slabs that are made again soon, whenever the usage crosses the budget.
		const uint64_t most    = MaxEmptySlabs * m_slab_size;
		const uint64_t max_cut = m_allow_full_kept_cut ? most : most / 2;
		m_kept_cut             = full ? std::min(m_kept_cut + CutPerFrame, max_cut)
		                              : m_kept_cut - std::min(m_kept_cut, CutPerFrame);
		const uint64_t limit   = most - m_kept_cut;
		// Not the last one: the next buffer or image would make it anew.
		const uint64_t max_empty = std::max<uint64_t>((limit + m_slab_size - 1) / m_slab_size, 1);
		const auto     pause     = std::chrono::milliseconds(full && m_strict ? 50 : 250);
		if (empty <= max_empty || (!full && slabs <= m_warmup_slabs) || now - m_last_trim < pause) {
			return;
		}
		unused      = last->memory;
		*last       = {};
		m_last_trim = now;
		m_stats.trimmed_slabs++;
	}
	FreeMemory(unused);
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
			continue;
		}
		stats.slab_bytes += slab.size;
		for (const auto& [offset, size]: slab.used) {
			stats.active_bytes += size;
		}
		stats.kept_slabs += slab.used.empty() ? 1 : 0;
	}
	stats.slack_bytes = stats.slab_bytes - stats.active_bytes;
	return stats;
}

} // namespace Kyty::GpuV2
