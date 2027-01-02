#include "graphics/gpu_v2/allocator/slabAllocator.h" // First: it sets VK_NO_PROTOTYPES.
#include "graphics/gpu_v2/device/vkDevice.h"

#include "common/emulatorConfig.h"
#include "graphics/gpu_v2/adapter/gpuV2Allocator.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>

namespace {

using namespace Kyty::GpuV2;

constexpr VkDeviceSize PoolSlab = TlsfHeap::MAX_SIZE; // What shares a pool goes into the large slabs.

struct Allocator {
	VkDeviceContext          vk;
	SlabAllocator            slabs;
	VmaVulkanFunctions       functions {}; // The host's own ways to the driver. Null where it has none.
	VmaDeviceMemoryCallbacks callbacks {};
	bool                     budget_ext = false;
	uint64_t                 max_budget = UINT64_MAX; // Of the card's memory, from the config.

	PFN_vkGetDeviceImageMemoryRequirements image_requirements  = nullptr;
	PFN_vkGetBufferMemoryRequirements2     buffer_requirements = nullptr;

	// Asking for the budget takes long, so it is asked for now and then, as VMA does.
	std::mutex                                budget_mutex;
	std::array<uint64_t, VK_MAX_MEMORY_HEAPS> usage {};
	std::array<uint64_t, VK_MAX_MEMORY_HEAPS> budget {};
	std::array<uint64_t, VK_MAX_MEMORY_HEAPS> blocks_then {};
	std::chrono::steady_clock::time_point     asked;
	uint32_t                                  changes = 0; // Blocks made or freed since.
};

struct Pool {
	uint32_t     type = 0;
	VkDeviceSize slab = PoolSlab;
};

Allocator& Get(VmaAllocator allocator) { return *reinterpret_cast<Allocator*>(allocator); }
SlabAllocation& Get(VmaAllocation allocation) { return *reinterpret_cast<SlabAllocation*>(allocation); }

SlabMemoryClass ClassOf(const VmaAllocationCreateInfo& info) {
	if ((info.requiredFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
		return SlabMemoryClass::DeviceLocal;
	}
	if ((info.flags & VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT) != 0) {
		return SlabMemoryClass::HostDownload;
	}
	if ((info.flags & VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT) != 0) {
		return info.usage == VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE ? SlabMemoryClass::Stream : SlabMemoryClass::HostUpload;
	}
	if (info.usage == VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE ||
	    (info.preferredFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
		return SlabMemoryClass::DeviceLocal;
	}
	return SlabMemoryClass::HostTexture;
}

void Describe(const SlabAllocation& alloc, VmaAllocationInfo& info) {
	info              = {};
	info.memoryType   = alloc.memory_type;
	info.deviceMemory = alloc.memory;
	info.offset       = alloc.offset;
	info.size         = alloc.size;
	info.pMappedData  = alloc.mapped;
}

VkResult Allocate(Allocator& self, const VkMemoryRequirements& requirements, const VmaAllocationCreateInfo& info,
                  SlabContent content, const VkMemoryDedicatedAllocateInfo* dedicated, VmaAllocation* allocation,
                  VmaAllocationInfo* allocated) {
	auto       alloc = std::make_unique<SlabAllocation>();
	bool       made  = false;
	if (info.pool != nullptr) {
		const auto& pool  = *reinterpret_cast<const Pool*>(info.pool);
		auto        only  = requirements;
		only.memoryTypeBits &= 1u << pool.type;
		const auto mem_class = self.slabs.MemoryTypeProperties(pool.type) & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
		                           ? SlabMemoryClass::DeviceLocal
		                           : SlabMemoryClass::HostTexture;
		made = self.slabs.AllocateRequirements(only, mem_class, content, dedicated, *alloc, pool.slab);
	} else {
		const auto mem_class = ClassOf(info);
		made = self.slabs.AllocateRequirements(requirements, mem_class, content, dedicated, *alloc);
		// What only prefers the card goes to system memory when the card has no more, and the other way round.
		// What the processor writes or reads has to stay in memory that is mapped.
		const auto other = mem_class == SlabMemoryClass::DeviceLocal   ? SlabMemoryClass::HostTexture
		                   : mem_class == SlabMemoryClass::HostTexture ? SlabMemoryClass::DeviceLocal
		                   : mem_class == SlabMemoryClass::Stream      ? SlabMemoryClass::HostUpload
		                                                               : mem_class;
		if (!made && other != mem_class && (info.requiredFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0) {
			made = self.slabs.AllocateRequirements(requirements, other, content, dedicated, *alloc);
		}
	}
	if (!made) {
		return VK_ERROR_OUT_OF_DEVICE_MEMORY;
	}
	if (allocated != nullptr) {
		Describe(*alloc, *allocated);
	}
	*allocation = reinterpret_cast<VmaAllocation>(alloc.release());
	return VK_SUCCESS;
}

void Release(Allocator& self, VmaAllocation allocation) {
	if (allocation != nullptr) {
		std::unique_ptr<SlabAllocation> alloc(&Get(allocation));
		self.slabs.FreeDevice(*alloc);
	}
}

template <typename Function>
Function Pick(Function host, Function driver) {
	return host != nullptr ? host : driver;
}

} // namespace

namespace Kyty::GpuV2 {

SlabUsage GetSlabUsage(VmaAllocator allocator, bool device_local) {
	const auto stats = Get(allocator).slabs.GetStats();
	return device_local ? SlabUsage {stats.active_bytes, stats.slab_bytes}
	                    : SlabUsage {stats.host_active_bytes, stats.host_bytes};
}

SlabUsage GetSharedUsage(VmaAllocator allocator, uint32_t memory_type) {
	const auto stats = Get(allocator).slabs.QuerySharedStats(memory_type);
	return {stats.active_bytes, stats.block_bytes, stats.small_bytes};
}

void PrintHoles(VmaAllocator allocator, std::FILE* out) {
	const auto mb = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };
	auto& slabs = Get(allocator).slabs;
	for (const bool host: {false, true}) {
		const auto holes = slabs.QueryHoles(host);
		std::fprintf(out,
		             "  HOLES in blocks of %s: %.1f MB = %u large ones without a user %.1f + others larger than asked "
		             "%.1f + %u empty shared ones %.1f + %u shared ones of %.0f MB %.1f (in loose ones %.1f) + %u of 64 MB "
		             "%.1f (in loose ones %.1f)\n",
		             host ? "system memory" : "the card", mb(holes.Bytes()), holes.kept_blocks, mb(holes.kept),
		             mb(holes.oversize), holes.empty_blocks, mb(holes.empty), holes.little.blocks,
		             mb(slabs.SlabSize()), mb(holes.little.holes), mb(holes.little.loose), holes.large.blocks,
		             mb(holes.large.holes), mb(holes.large.loose));
	}
	const auto loose = slabs.QueryLoose();
	std::fprintf(out, "  LOOSE_BLOCKS of the card: %u, %.1f MB, kept by", loose.blocks, mb(loose.bytes));
	for (const auto& [name, kind]: {std::pair {"buffers", loose.linear}, std::pair {"images", loose.optimal}}) {
		std::fprintf(out,
		             " | %u %s %.1f MB: up to 1 MB %.1f, up to 8 MB %.1f, larger %.1f; made in the last 10 s %.1f, "
		             "minute %.1f, before %.1f",
		             kind.count, name, mb(kind.bytes), mb(kind.by_size[0]), mb(kind.by_size[1]), mb(kind.by_size[2]),
		             mb(kind.by_age[0]), mb(kind.by_age[1]), mb(kind.by_age[2]));
	}
	std::fputc('\n', out);
}

std::vector<LooseBlock> ListLooseBlocks(VmaAllocator allocator) {
	std::vector<LooseBlock> blocks;
	for (auto& slab: Get(allocator).slabs.ListLoose()) {
		blocks.push_back({slab.memory, slab.id, slab.used, slab.size - slab.used, std::move(slab.owners)});
	}
	return blocks;
}

void SetBlockUser(VmaAllocator allocator, VmaAllocation allocation, BlockUser user, uint32_t id) {
	if (allocation != nullptr) {
		Get(allocator).slabs.SetOwner(Get(allocation), uint64_t {static_cast<uint32_t>(user)} << 32u | id);
	}
}

void DrainBlock(VmaAllocator allocator, VkDeviceMemory memory) { Get(allocator).slabs.Drain(memory); }

bool HasRoomInBlocks(VmaAllocator allocator, uint64_t size, uint64_t alignment) {
	return Get(allocator).slabs.HasRoom(size, alignment);
}

void TrimSlabs(VmaAllocator allocator, bool over_budget, bool card_full) {
	Get(allocator).slabs.TrimOne(over_budget, card_full);
}

void WarmupSlabs(VmaAllocator allocator, uint32_t memory_type, uint32_t count, bool little) {
	auto&      slabs = Get(allocator).slabs;
	const auto size  = little ? slabs.SlabSize() : PoolSlab;
	(void)slabs.Warmup(memory_type, static_cast<uint32_t>(count * (PoolSlab / size)), size);
}

void NoteFrame(VmaAllocator allocator) { Get(allocator).slabs.NoteFrame(); }

} // namespace Kyty::GpuV2

VkResult vmaCreateAllocator(const VmaAllocatorCreateInfo* info, VmaAllocator* allocator) {
	auto                   self = std::make_unique<Allocator>();
	const auto             cfg  = Config::GetGpuBackendConfig();
	ExternalVkDevice       ext;
	ext.instance               = info->instance;
	ext.physical_device        = info->physicalDevice;
	ext.device                 = info->device;
	ext.memory_only            = true;
	ext.supports_memory_budget = (info->flags & VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT) != 0;
	// Priorities are the host's business: its vkAllocateMemory adds them.
	std::string err;
	if (!self->vk.InitializeFromExternal(ext, cfg, &err) ||
	    !self->slabs.Initialize(
	        self->vk, cfg, &err, (info->flags & VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT) != 0,
	        {.allocate = info->pVulkanFunctions != nullptr ? info->pVulkanFunctions->vkAllocateMemory : nullptr,
	         .free     = info->pVulkanFunctions != nullptr ? info->pVulkanFunctions->vkFreeMemory : nullptr,
	         .on_memory =
	             [raw = self.get()](uint32_t type, VkDeviceSize size, bool freed, VkDeviceMemory memory) {
		             {
			             std::scoped_lock lock(raw->budget_mutex);
			             raw->changes++;
		             }
		             const auto& callbacks = raw->callbacks;
		             const auto  call      = freed ? callbacks.pfnFree : callbacks.pfnAllocate;
		             if (call != nullptr) {
			             call(reinterpret_cast<VmaAllocator>(raw), type, memory, size, callbacks.pUserData);
		             }
	             }})) {
		return VK_ERROR_INITIALIZATION_FAILED;
	}
	// Nothing to warm up unless asked, see WarmupSlabs.
	self->slabs.EndWarmup();
	if (info->pVulkanFunctions != nullptr) {
		self->functions = *info->pVulkanFunctions;
	}
	if (info->pDeviceMemoryCallbacks != nullptr) {
		self->callbacks = *info->pDeviceMemoryCallbacks;
	}
	self->budget_ext      = ext.supports_memory_budget;
	if (cfg.vram_budget_mb != 0) {
		self->max_budget = uint64_t {cfg.vram_budget_mb} << 20u;
	}
	const auto device_fn  = [&](const char* name) { return self->vk.Fn().vkGetDeviceProcAddr(info->device, name); };
	self->image_requirements =
	    reinterpret_cast<PFN_vkGetDeviceImageMemoryRequirements>(device_fn("vkGetDeviceImageMemoryRequirements"));
	self->buffer_requirements =
	    reinterpret_cast<PFN_vkGetBufferMemoryRequirements2>(device_fn("vkGetBufferMemoryRequirements2"));
	if (self->image_requirements == nullptr || self->buffer_requirements == nullptr) {
		return VK_ERROR_INITIALIZATION_FAILED;
	}
	*allocator = reinterpret_cast<VmaAllocator>(self.release());
	return VK_SUCCESS;
}

void vmaDestroyAllocator(VmaAllocator allocator) {
	if (allocator != nullptr) {
		std::unique_ptr<Allocator> self(&Get(allocator));
		self->slabs.Shutdown();
		self->vk.Shutdown();
	}
}

void vmaGetHeapBudgets(VmaAllocator allocator, VmaBudget* budgets) {
	auto&                                          self = Get(allocator);
	std::array<SlabHeapStats, VK_MAX_MEMORY_HEAPS> heaps;
	self.slabs.QueryHeapStats(heaps);
	const auto& memory = self.vk.MemoryProperties();
	std::scoped_lock lock(self.budget_mutex);
	const auto       now = std::chrono::steady_clock::now();
	if (self.budget_ext && (self.changes >= 30 || now - self.asked >= std::chrono::milliseconds(100))) {
		VkPhysicalDeviceMemoryBudgetPropertiesEXT budget {
		    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
		VkPhysicalDeviceMemoryProperties2 properties {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
		                                              .pNext = &budget};
		self.vk.Fn().vkGetPhysicalDeviceMemoryProperties2(self.vk.PhysicalDevice(), &properties);
		for (uint32_t heap = 0; heap < memory.memoryHeapCount; heap++) {
			self.usage[heap]       = budget.heapUsage[heap];
			self.budget[heap]      = budget.heapBudget[heap];
			self.blocks_then[heap] = heaps[heap].block_bytes;
		}
		self.asked   = now;
		self.changes = 0;
	}
	for (uint32_t heap = 0; heap < memory.memoryHeapCount; heap++) {
		const uint64_t blocks = heaps[heap].block_bytes;
		auto&          out    = budgets[heap];
		out                        = {};
		out.statistics.blockCount      = heaps[heap].block_count;
		out.statistics.allocationCount = heaps[heap].alloc_count;
		out.statistics.blockBytes      = blocks;
		out.statistics.allocationBytes = heaps[heap].active_bytes;
		if (self.budget_ext) {
			const uint64_t then = self.blocks_then[heap];
			const uint64_t was  = self.usage[heap];
			out.usage  = blocks >= then ? was + (blocks - then) : was - std::min(was, then - blocks);
			out.budget = self.budget[heap];
		} else {
			out.usage  = blocks;
			out.budget = memory.memoryHeaps[heap].size / 10 * 8;
		}
		if (heap == memory.memoryTypes[self.vk.DeviceLocalMemType()].heapIndex) {
			out.budget = std::min<uint64_t>(out.budget, self.max_budget);
		}
	}
}

VkResult vmaFindMemoryTypeIndex(VmaAllocator allocator, uint32_t bits, const VmaAllocationCreateInfo* info,
                                uint32_t* type) {
	auto& slabs = Get(allocator).slabs;
	*type       = slabs.FindMemoryType(bits, ClassOf(*info));
	if (*type == UINT32_MAX && (info->requiredFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0) {
		*type = slabs.FindMemoryType(bits, SlabMemoryClass::DeviceLocal);
	}
	return *type != UINT32_MAX ? VK_SUCCESS : VK_ERROR_FEATURE_NOT_PRESENT;
}

VkResult vmaFindMemoryTypeIndexForImageInfo(VmaAllocator allocator, const VkImageCreateInfo* image,
                                            const VmaAllocationCreateInfo* info, uint32_t* type) {
	auto&                                 self = Get(allocator);
	const VkDeviceImageMemoryRequirements query {.sType       = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
	                                             .pCreateInfo = image};
	VkMemoryRequirements2 requirements {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
	self.image_requirements(self.vk.Device(), &query, &requirements);
	return vmaFindMemoryTypeIndex(allocator, requirements.memoryRequirements.memoryTypeBits, info, type);
}

// A pool is only a type of memory whose allocations share the large slabs.
VkResult vmaCreatePool(VmaAllocator, const VmaPoolCreateInfo* info, VmaPool* pool) {
	*pool = reinterpret_cast<VmaPool>(new Pool {info->memoryTypeIndex, PoolSlab});
	return VK_SUCCESS;
}

void vmaDestroyPool(VmaAllocator, VmaPool pool) { delete reinterpret_cast<Pool*>(pool); }

VkResult vmaAllocateMemory(VmaAllocator allocator, const VkMemoryRequirements* requirements,
                           const VmaAllocationCreateInfo* info, VmaAllocation* allocation,
                           VmaAllocationInfo* allocated) {
	// Images and buffers may both come here, so it is taken for an image and stays a granule from buffers.
	return Allocate(Get(allocator), *requirements, *info, SlabContent::Optimal, nullptr, allocation, allocated);
}

void vmaFreeMemory(VmaAllocator allocator, VmaAllocation allocation) { Release(Get(allocator), allocation); }

VkResult vmaCreateImage(VmaAllocator allocator, const VkImageCreateInfo* create,
                        const VmaAllocationCreateInfo* info, VkImage* image, VmaAllocation* allocation,
                        VmaAllocationInfo* allocated) {
	auto&       self   = Get(allocator);
	const auto& fn     = self.vk.Fn();
	const auto  device = self.vk.Device();
	*image             = VK_NULL_HANDLE;
	*allocation        = nullptr;
	if (const auto result = Pick(self.functions.vkCreateImage, fn.vkCreateImage)(device, create, nullptr, image);
	    result != VK_SUCCESS) {
		return result;
	}
	VkMemoryDedicatedRequirements own {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
	VkMemoryRequirements2         requirements {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &own};
	const VkImageMemoryRequirementsInfo2 query {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
	                                            .image = *image};
	fn.vkGetImageMemoryRequirements2(device, &query, &requirements);
	// Only what the driver cannot share gets tied memory: a tied block is not used again.
	const VkMemoryDedicatedAllocateInfo tied {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
	                                          .image = *image};
	auto result = Allocate(self, requirements.memoryRequirements, *info, SlabContent::Optimal,
	                       own.requiresDedicatedAllocation == VK_TRUE ? &tied : nullptr, allocation, allocated);
	if (result == VK_SUCCESS) {
		const auto& alloc = Get(*allocation);
		result = Pick(self.functions.vkBindImageMemory, fn.vkBindImageMemory)(device, *image, alloc.memory,
		                                                                     alloc.offset);
	}
	if (result != VK_SUCCESS) {
		vmaDestroyImage(allocator, *image, *allocation);
		*image      = VK_NULL_HANDLE;
		*allocation = nullptr;
	}
	return result;
}

VkResult vmaCreateBuffer(VmaAllocator allocator, const VkBufferCreateInfo* create,
                         const VmaAllocationCreateInfo* info, VkBuffer* buffer, VmaAllocation* allocation,
                         VmaAllocationInfo* allocated) {
	auto&       self   = Get(allocator);
	const auto& fn     = self.vk.Fn();
	const auto  device = self.vk.Device();
	*buffer            = VK_NULL_HANDLE;
	*allocation        = nullptr;
	if (const auto result = Pick(self.functions.vkCreateBuffer, fn.vkCreateBuffer)(device, create, nullptr, buffer);
	    result != VK_SUCCESS) {
		return result;
	}
	VkMemoryDedicatedRequirements own {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
	VkMemoryRequirements2         requirements {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &own};
	const VkBufferMemoryRequirementsInfo2 query {.sType  = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
	                                             .buffer = *buffer};
	self.buffer_requirements(device, &query, &requirements);
	const VkMemoryDedicatedAllocateInfo tied {.sType  = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
	                                          .buffer = *buffer};
	// shortcut: VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT is not looked at; only host buffers ask for it.
	auto result = Allocate(self, requirements.memoryRequirements, *info, SlabContent::Linear,
	                       own.requiresDedicatedAllocation == VK_TRUE ? &tied : nullptr, allocation, allocated);
	if (result == VK_SUCCESS) {
		const auto& alloc = Get(*allocation);
		result = Pick(self.functions.vkBindBufferMemory, fn.vkBindBufferMemory)(device, *buffer, alloc.memory,
		                                                                       alloc.offset);
	}
	if (result != VK_SUCCESS) {
		vmaDestroyBuffer(allocator, *buffer, *allocation);
		*buffer     = VK_NULL_HANDLE;
		*allocation = nullptr;
	}
	return result;
}

void vmaDestroyImage(VmaAllocator allocator, VkImage image, VmaAllocation allocation) {
	auto& self = Get(allocator);
	if (image != VK_NULL_HANDLE) {
		Pick(self.functions.vkDestroyImage, self.vk.Fn().vkDestroyImage)(self.vk.Device(), image, nullptr);
	}
	Release(self, allocation);
}

void vmaDestroyBuffer(VmaAllocator allocator, VkBuffer buffer, VmaAllocation allocation) {
	auto& self = Get(allocator);
	if (buffer != VK_NULL_HANDLE) {
		Pick(self.functions.vkDestroyBuffer, self.vk.Fn().vkDestroyBuffer)(self.vk.Device(), buffer, nullptr);
	}
	Release(self, allocation);
}

void vmaGetAllocationInfo(VmaAllocator, VmaAllocation allocation, VmaAllocationInfo* info) {
	Describe(Get(allocation), *info);
}

void vmaGetAllocationInfo2(VmaAllocator, VmaAllocation allocation, VmaAllocationInfo2* info) {
	*info = {};
	Describe(Get(allocation), info->allocationInfo);
	info->blockSize       = info->allocationInfo.size;
	info->dedicatedMemory = Get(allocation).dedicated ? VK_TRUE : VK_FALSE;
}

void vmaGetAllocationMemoryProperties(VmaAllocator allocator, VmaAllocation allocation,
                                      VkMemoryPropertyFlags* flags) {
	*flags = Get(allocator).slabs.MemoryTypeProperties(Get(allocation).memory_type);
}

VkResult vmaFlushAllocation(VmaAllocator allocator, VmaAllocation allocation, VkDeviceSize offset,
                            VkDeviceSize size) {
	Get(allocator).slabs.FlushHostRange(Get(allocation), offset, size);
	return VK_SUCCESS;
}

VkResult vmaInvalidateAllocation(VmaAllocator allocator, VmaAllocation allocation, VkDeviceSize offset,
                                 VkDeviceSize size) {
	Get(allocator).slabs.InvalidateHostRange(Get(allocation), offset, size);
	return VK_SUCCESS;
}
