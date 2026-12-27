#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {

// Every VkDeviceMemory in a device-local type gets the highest priority. At the default 0.5, one
// allocated while the card is full stays in system memory, although textures of the host heap that
// the driver placed on the card could make room. VMA cannot do this: its shared blocks have 0.5.
static uint32_t g_device_local_types = 0;

static VKAPI_ATTR VkResult VKAPI_CALL AllocateWithPriority(VkDevice                     device,
                                                           const VkMemoryAllocateInfo*  info,
                                                           const VkAllocationCallbacks* callbacks,
                                                           VkDeviceMemory*              memory) {
	const bool local = (g_device_local_types >> info->memoryTypeIndex & 1u) != 0;
	const VkMemoryPriorityAllocateInfoEXT priority {
	    .sType    = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT,
	    .pNext    = info->pNext,
	    .priority = local ? 1.0f : 0.5f};
	auto prioritized  = *info;
	prioritized.pNext = &priority;
	return VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory(device, &prioritized, callbacks, memory);
}

static bool DisabledByEnvironment(const char* name);

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	// Windows makes one or two more of its slow steps for it with every allocation.
	if (memory_priority_enabled && !DisabledByEnvironment("KYTY_MEMORY_PRIORITY")) {
		g_device_local_types = 0;
		for (uint32_t type = 0; type < physical_device_memory_properties.memoryTypeCount; type++) {
			g_device_local_types |= static_cast<uint32_t>(IsDeviceLocal(type)) << type;
		}
		functions.vkAllocateMemory = AllocateWithPriority;
	}

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	// VMA's 256 MiB blocks keep what a loading screen freed: up to 0.8 GB on a card that is full.
	info.preferredLargeHeapBlockSize = MemoryBlockSize;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}

	// Counted here because the caches ask on every collection, and VMA's own statistics by memory
	// type walk every allocation.
	VmaDeviceMemoryCallbacks callbacks {};
	callbacks.pUserData   = this;
	callbacks.pfnAllocate = [](VmaAllocator, uint32_t type, VkDeviceMemory, VkDeviceSize size, void* data) {
		auto& context = *static_cast<GraphicContext*>(data);
		context.m_device_memories++;
		context.memories_made++;
		Common::LongFrames::AddVideoMemory(size, false);
		if (!context.physical_device_memory_properties.memoryTypes[type].propertyFlags) {
			context.m_hidden_host_blocks += size;
		}
	};
	callbacks.pfnFree = [](VmaAllocator, uint32_t type, VkDeviceMemory, VkDeviceSize size, void* data) {
		auto& context = *static_cast<GraphicContext*>(data);
		context.m_device_memories--;
		Common::LongFrames::AddVideoMemory(size, true);
		if (!context.physical_device_memory_properties.memoryTypes[type].propertyFlags) {
			context.m_hidden_host_blocks -= size;
		}
	};
	info.pDeviceMemoryCallbacks = &callbacks;

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	if (physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
		// Other device memory needs about 7.5 GiB, so cards up to 8 GiB reserve none for textures.
		// NVIDIA drivers still keep host-placed textures in video memory while there is room.
		constexpr uint64_t others = 7680ull << 20u;
		uint64_t           local  = 0;
		for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
			const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
			if (properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
				local = std::max<uint64_t>(local, properties.size);
			}
		}
		m_texture_device_limit = local > 8192ull << 20u ? local - others : 0;
		if (const auto* limit = std::getenv("KYTY_TEXTURE_VRAM_MB"); limit != nullptr) {
			m_texture_device_limit = std::strtoull(limit, nullptr, 10) << 20u;
		}
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	if (m_free_thread.joinable()) {
		m_free_thread.request_stop(); // It frees what is left first.
		m_free_thread.join();
	}
	device.destroySemaphore(texture_bind_semaphore, nullptr);
	texture_bind_semaphore = nullptr;
	texture_binds          = 0;
	vmaDestroyBuffer(allocator, m_measure_buffer, m_measure_memory);
	m_measure_buffer = nullptr;
	m_measure_memory = nullptr;
	m_measure_size   = 0;
	for (auto& pool: m_texture_pools) {
		if (pool != nullptr) {
			vmaDestroyPool(allocator, pool.exchange(nullptr));
		}
	}
	for (const auto& [pool, type]: m_blocks) {
		vmaDestroyPool(allocator, pool);
	}
	m_blocks.clear();
	m_levels.clear();
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

static bool DisabledByEnvironment(const char* name) {
	const auto* value = std::getenv(name);
	return value != nullptr && value[0] == '0';
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage - std::min<uint64_t>(usage, m_freeing_device_bytes);
}

// System-memory blocks the driver charges to the card instead: usage missing from the host heap that
// the device heap shows beyond its own blocks. Past the host heap's budget they cannot leave the
// card, so they count again.
// Only blocks the host cannot map (`hidden`) are ever charged so.
static constexpr uint64_t MischargedHostBytes(const VmaBudget& host, const VmaBudget& device,
                                              uint64_t hidden) {
	const auto below = [](uint64_t value, uint64_t limit) {
		return limit > value ? limit - value : uint64_t {0};
	};
	return host.statistics.blockBytes > host.budget
	           ? 0
	           : std::min({below(host.usage, host.statistics.blockBytes),
	                       below(device.statistics.blockBytes, device.usage), hidden});
}
// In MB: an RTX 3070 Ti, a driver that charges each heap its own blocks, one that reports no host
// usage, system memory over its budget, and few blocks the host cannot map.
static_assert(MischargedHostBytes({{0, 0, 4256}, 573, 15556}, {{0, 0, 3659}, 8314, 7009}, 3808) == 3683);
static_assert(MischargedHostBytes({{0, 0, 4256}, 4500, 15556}, {{0, 0, 3659}, 4500, 7009}, 3808) == 0);
static_assert(MischargedHostBytes({{0, 0, 4256}, 0, 15556}, {{0, 0, 3659}, 3800, 7009}, 3808) == 141);
static_assert(MischargedHostBytes({{0, 0, 4256}, 573, 4000}, {{0, 0, 3659}, 8314, 7009}, 3808) == 0);
static_assert(MischargedHostBytes({{0, 0, 4256}, 0, 15556}, {{0, 0, 3659}, 8314, 7009}, 500) == 500);

uint64_t GraphicContext::GetCacheMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr || DisabledByEnvironment("KYTY_CACHE_BUDGET_FIX") ||
	    physical_device_properties.deviceType != vk::PhysicalDeviceType::eDiscreteGpu) {
		return GetDeviceMemoryUsage();
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	VmaBudget host {};
	uint32_t  device = 0; // The card's largest heap, which the driver charges.
	uint64_t  usage  = 0;
	uint64_t  size   = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		if (properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) {
			usage += budgets[heap].usage;
			if (properties.size > size) {
				size   = properties.size;
				device = heap;
			}
			continue;
		}
		host.statistics.blockBytes += budgets[heap].statistics.blockBytes;
		host.usage += budgets[heap].usage;
		host.budget += budgets[heap].budget;
	}
	usage -= MischargedHostBytes(host, budgets[device], GetHiddenHostBlocks());
	return usage - std::min<uint64_t>(usage, m_freeing_device_bytes);
}

bool GraphicContext::IsCardFull() const {
	return IsOverBudget(-static_cast<int64_t>(m_freeing_device_bytes));
}

bool GraphicContext::IsOverBudget(int64_t more) const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return false;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	uint64_t size = 0;
	bool     over = false;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		if ((properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal) && properties.size > size) {
			size = properties.size;
			over = static_cast<int64_t>(budgets[heap].usage) + more >
			       static_cast<int64_t>(budgets[heap].budget);
		}
	}
	return over;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .allocated    = budgets[heap].statistics.allocationBytes,
		               .blocks       = budgets[heap].statistics.blockBytes,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint32_t GraphicContext::FindTransferQueueFamily(vk::PhysicalDevice device) {
	if (DisabledByEnvironment("KYTY_TRANSFER_READBACK")) {
		return static_cast<uint32_t>(-1);
	}
	const auto families = device.getQueueFamilyProperties();
	for (uint32_t family = 0; family < families.size(); family++) {
		const auto flags = families[family].queueFlags;
		if (families[family].queueCount != 0 && (flags & vk::QueueFlagBits::eTransfer) &&
		    !(flags & (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute))) {
			return family;
		}
	}
	return static_cast<uint32_t>(-1);
}

bool GraphicContext::FinishedCopiesFirst() {
	static const bool enabled = !DisabledByEnvironment("KYTY_READY_TRANSFER_QUEUE");
	return enabled;
}

uint32_t GraphicContext::TransferQueueCount(vk::PhysicalDevice device, uint32_t family) {
	const auto families = device.getQueueFamilyProperties();
	return family < families.size() && FinishedCopiesFirst()
	           ? std::min(families[family].queueCount, 2u)
	           : 1u;
}

bool GraphicContext::SupportsSparseBuffers(vk::PhysicalDevice device, uint32_t family) {
	const auto families = device.getQueueFamilyProperties();
	const auto features = device.getFeatures();
	return !DisabledByEnvironment("KYTY_SPARSE_BDA") && family < families.size() &&
	       (families[family].queueFlags & vk::QueueFlagBits::eSparseBinding) &&
	       features.sparseBinding && features.sparseResidencyBuffer &&
	       device.getProperties().sparseProperties.residencyNonResidentStrict;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

// Large images get memory of their own, which goes back to the driver with them. The driver
// rounds it up to 64 KiB. A device promises only so many (4096 on NVIDIA), and VMA does not watch
// the limit when asked for dedicated memory, so the last quarter is kept for shared blocks.
VmaAllocationCreateFlags GraphicContext::DedicatedFlag(uint64_t size) const {
	return size >= 512u << 10u && m_device_memories < physical_device_properties.limits
	                                                          .maxMemoryAllocationCount / 4u * 3u
	           ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT
	           : 0;
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image,
                                 bool texture) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	VmaAllocationCreateInfo alloc_info {};
	// Not WITHIN_BUDGET: that would silently put late images, mostly render targets, in system
	// memory.
	alloc_info.usage = texture && m_texture_device_bytes >= m_texture_device_limit
	                       ? VMA_MEMORY_USAGE_AUTO_PREFER_HOST
	                       : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	const vk::DeviceImageMemoryRequirements query {.pCreateInfo = &image_info};
	vk::MemoryDedicatedRequirements         own {};
	vk::MemoryRequirements2                 requirements {.pNext = &own};
	device.getImageMemoryRequirements(&query, &requirements);
	const auto size  = requirements.memoryRequirements.size;
	static const bool in_blocks = !DisabledByEnvironment("KYTY_TEXTURE_BLOCKS");
	const bool        share     = texture && in_blocks && texture_blocks && size <= MemoryBlockSize / 2;
	alloc_info.flags = share ? 0 : DedicatedFlag(size);
	// NVIDIA's driver wants memory of their own for images from 2 MB on.
	const bool in_block = !texture && !own.prefersDedicatedAllocation && !own.requiresDedicatedAllocation;
	if (!texture && !in_block && alloc_info.flags != 0) {
		WaitForRoom(size);
	}

	VmaAllocationInfo allocated {};
	vk::Image::CType native_image = VK_NULL_HANDLE;
	const auto       create       = [&] {
		return vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
		                      &alloc_info, &native_image, &image.allocation, &allocated);
	};
	auto result = Allocate([&] {
		if (vk::Image plain = nullptr;
		    in_block && device.createImage(&image_info, nullptr, &plain) == vk::Result::eSuccess) {
			if (AllocateInBlock(static_cast<VkMemoryRequirements>(requirements.memoryRequirements),
			                    image.allocation, allocated) == VK_SUCCESS) [[likely]] {
				RequireVulkanSuccess(device.bindImageMemory(plain, allocated.deviceMemory, allocated.offset),
				                     "bind an image in a block");
				native_image = plain;
				return VK_SUCCESS;
			}
			image.allocation = nullptr;
			device.destroyImage(plain, nullptr);
		}
		if (share) {
			uint32_t   type  = 0;
			const auto found = vmaFindMemoryTypeIndexForImageInfo(
			    allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info), &alloc_info, &type);
			if (found != VK_SUCCESS || (alloc_info.pool = GetTexturePool(type)) == nullptr) {
				return found != VK_SUCCESS ? found : VK_ERROR_OUT_OF_DEVICE_MEMORY;
			}
		}
		return create();
	});
	if (share && result != vk::Result::eSuccess) [[unlikely]] {
		// No room for a whole block, but maybe for the image, or in another type of memory.
		alloc_info.pool  = nullptr;
		alloc_info.flags = DedicatedFlag(size);
		result           = static_cast<vk::Result>(create());
	}
	image.image = native_image;
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		return false;
	}
	DescribeImage(image_info, allocated, texture, image);
	return true;
}

bool GraphicContext::OverlaysLevels() const {
	static const bool enabled = !DisabledByEnvironment("KYTY_OVERLAID_LEVELS");
	// Only its drivers are known to leave a level alone that no command names, whatever happens to the
	// rest of the image.
	constexpr uint32_t Nvidia = 0x10de;
	return enabled && overlaid_levels && physical_device_properties.vendorID == Nvidia &&
	       ready_transfer_queue != nullptr;
}

bool GraphicContext::OverlaysLevels(vk::Format format, vk::Extent3D extent, uint32_t levels) const {
	return OverlaysLevels() && std::ranges::none_of(m_levels, [&](const auto& kind) {
		return kind.second == 0 && kind.first[0] == static_cast<uint32_t>(format) &&
		       kind.first[1] == extent.width && kind.first[2] == extent.height && kind.first[3] == levels;
	});
}

VmaPool GraphicContext::GetTexturePool(uint32_t type) {
	auto& pool = m_texture_pools[type];
	if (pool == nullptr) [[unlikely]] {
		VmaPoolCreateInfo info {};
		info.memoryTypeIndex = type;
		info.blockSize       = MemoryBlockSize;
		VmaPool created      = nullptr;
		if (vmaCreatePool(allocator, &info, &created) == VK_SUCCESS) {
			pool = created;
		}
	}
	return pool;
}

VkResult GraphicContext::AllocateInBlock(const VkMemoryRequirements& requirements,
                                         VmaAllocation& allocation, VmaAllocationInfo& allocated) {
	static const bool       enabled = !DisabledByEnvironment("KYTY_KEEP_BLOCKS");
	VmaAllocationCreateInfo info {};
	info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	uint32_t type      = 0;
	if (!enabled || requirements.size > MemoryBlockSize / 2 ||
	    vmaFindMemoryTypeIndex(allocator, requirements.memoryTypeBits, &info, &type) != VK_SUCCESS) {
		return VK_ERROR_FEATURE_NOT_PRESENT;
	}
	{
		std::scoped_lock lock(m_blocks_mutex);
		for (const auto& [pool, pool_type]: m_blocks) { // In order, so that the last ones get empty.
			info.pool = pool;
			if (pool_type == type && vmaAllocateMemory(allocator, &requirements, &info, &allocation,
			                                           &allocated) == VK_SUCCESS) {
				return VK_SUCCESS;
			}
		}
	}
	WaitForRoom(MemoryBlockSize); // Without the lock, as the thread that frees takes it too.
	VmaPoolCreateInfo pool_info {};
	pool_info.memoryTypeIndex = type;
	pool_info.blockSize       = MemoryBlockSize;
	pool_info.minBlockCount   = 1;
	pool_info.maxBlockCount   = 1;
	info.pool                 = nullptr;
	if (const auto result = vmaCreatePool(allocator, &pool_info, &info.pool); result != VK_SUCCESS) {
		return result;
	}
	const auto result = vmaAllocateMemory(allocator, &requirements, &info, &allocation, &allocated);
	std::scoped_lock lock(m_blocks_mutex);
	m_blocks.emplace_back(info.pool, type);
	return result;
}

bool GraphicContext::CreateBufferInBlock(const vk::BufferCreateInfo& info, VkBuffer& buffer,
                                         VmaAllocation& allocation, VmaAllocationInfo& allocated) {
	vk::Buffer native = nullptr;
	if (info.size > MemoryBlockSize / 2 ||
	    device.createBuffer(&info, nullptr, &native) != vk::Result::eSuccess) {
		return false;
	}
	const auto requirements = static_cast<VkMemoryRequirements>(device.getBufferMemoryRequirements(native));
	if (AllocateInBlock(requirements, allocation, allocated) != VK_SUCCESS) [[unlikely]] {
		allocation = nullptr;
		device.destroyBuffer(native, nullptr);
		return false;
	}
	RequireVulkanSuccess(device.bindBufferMemory(native, allocated.deviceMemory, allocated.offset),
	                     "bind a buffer in a block");
	buffer = native;
	return true;
}

void GraphicContext::TrimBlocks() {
	const size_t         max_empty = IsCardFull() ? 1 : 3;
	size_t               empty     = 0;
	std::vector<VmaPool> unused;
	{
		std::scoped_lock lock(m_blocks_mutex);
		std::erase_if(m_blocks, [&](const auto& block) {
			VmaStatistics statistics {};
			vmaGetPoolStatistics(allocator, block.first, &statistics);
			if (statistics.allocationCount != 0 || ++empty <= max_empty) {
				return false;
			}
			unused.push_back(block.first);
			return true;
		});
	}
	for (const auto pool: unused) {
		vmaDestroyPool(allocator, pool);
	}
}

std::pair<uint64_t, uint64_t> GraphicContext::GetBlocks() {
	uint64_t         used = 0, blocks = 0;
	std::scoped_lock lock(m_blocks_mutex);
	for (const auto& [pool, type]: m_blocks) {
		VmaStatistics statistics {};
		vmaGetPoolStatistics(allocator, pool, &statistics);
		used += statistics.allocationBytes;
		blocks += statistics.blockBytes;
	}
	return {used, blocks};
}

std::pair<uint64_t, uint64_t> GraphicContext::GetTextureBlocks() const {
	uint64_t used = 0, blocks = 0;
	for (const auto& pool: m_texture_pools) {
		if (pool != nullptr) {
			VmaStatistics statistics {};
			vmaGetPoolStatistics(allocator, pool.load(), &statistics);
			used += statistics.allocationBytes;
			blocks += statistics.blockBytes;
		}
	}
	return {used, blocks};
}

std::optional<uint64_t> GraphicContext::MeasureLevels(const vk::ImageCreateInfo& info,
                                                      uint32_t first_level) {
	// The image has memory for all levels here, with a buffer over it. Whatever is not zero there after the
	// levels were filled is theirs. It comes from the textures' blocks, so Windows is not asked for any.
	vk::Image native = nullptr;
	if (device.createImage(&info, nullptr, &native) != vk::Result::eSuccess) {
		return 0;
	}
	auto       requirements = static_cast<VkMemoryRequirements>(device.getImageMemoryRequirements(native));
	const auto size         = requirements.size;
	if (size > MemoryBlockSize) {
		device.destroyImage(native, nullptr);
		return 0;
	}

	const vk::BufferCreateInfo buffer_info {.size  = size,
	                                        .usage = vk::BufferUsageFlagBits::eTransferSrc |
	                                                 vk::BufferUsageFlagBits::eTransferDst};
	vk::Buffer over = nullptr;
	RequireVulkanSuccess(device.createBuffer(&buffer_info, nullptr, &over), "create a buffer over an image");
	const auto over_requirements = device.getBufferMemoryRequirements(over);
	const auto alignment = requirements.alignment;
	requirements.size      = std::max<uint64_t>(requirements.size, over_requirements.size);
	requirements.alignment = std::max<uint64_t>(requirements.alignment, over_requirements.alignment);
	VmaAllocationCreateInfo memory_info {};
	memory_info.preferredFlags = m_texture_device_bytes >= m_texture_device_limit
	                                 ? 0
	                                 : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	uint32_t   type = 0;
	const bool found =
	    vmaFindMemoryTypeIndex(allocator, requirements.memoryTypeBits, &memory_info, &type) == VK_SUCCESS;
	requirements.memoryTypeBits &= over_requirements.memoryTypeBits;
	if (found && (requirements.memoryTypeBits >> type & 1u) != 0) {
		memory_info.pool = GetTexturePool(type);
	} else {
		memory_info.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT; // Blocks of that type would stay unused.
	}
	if (m_measure_size < size) {
		// Enough for a texture of 4096 x 4096 with 16 bytes per block, so that it seldom has to grow.
		constexpr uint64_t         Usual = 24ull << 20u;
		const vk::BufferCreateInfo host_buffer {.size  = std::max(size, Usual), .usage = buffer_info.usage};
		VmaAllocationCreateInfo    host_info {};
		host_info.usage = VMA_MEMORY_USAGE_AUTO;
		host_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT |
		                  VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
		vmaDestroyBuffer(allocator, m_measure_buffer, m_measure_memory);
		vk::Buffer::CType created = VK_NULL_HANDLE;
		m_measure_memory          = nullptr;
		const auto result         = vmaCreateBuffer(
            allocator, static_cast<const vk::BufferCreateInfo::NativeType*>(host_buffer), &host_info, &created,
            &m_measure_memory, &m_measure_info);
		m_measure_buffer = created;
		m_measure_size   = result == VK_SUCCESS ? host_buffer.size : 0;
	}
	const auto              host   = m_measure_buffer;
	VmaAllocation           memory = nullptr;
	VmaAllocationInfo       allocated {};
	std::optional<uint64_t> begin;
	if (requirements.memoryTypeBits != 0 && m_measure_size >= size &&
	    vmaAllocateMemory(allocator, &requirements, &memory_info, &memory, &allocated) == VK_SUCCESS) {
		RequireVulkanSuccess(device.bindImageMemory(native, allocated.deviceMemory, allocated.offset),
		                     "bind an image to measure");
		RequireVulkanSuccess(device.bindBufferMemory(over, allocated.deviceMemory, allocated.offset),
		                     "bind a buffer over an image");
		std::vector<vk::BufferImageCopy> levels;
		uint64_t                         filled = 0;
		const auto                       block  = vk::blockExtent(info.format);
		for (uint32_t level = first_level; level < info.mipLevels; level++) {
			const vk::Extent3D extent {std::max(info.extent.width >> level, 1u),
			                           std::max(info.extent.height >> level, 1u), 1u};
			levels.push_back({.bufferOffset     = filled,
			                  .imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, 1},
			                  .imageExtent      = extent});
			filled += static_cast<uint64_t>((extent.width + block[0] - 1u) / block[0]) *
			          ((extent.height + block[1] - 1u) / block[1]) * vk::blockSize(info.format);
		}
		EXIT_IF(filled > size);
		std::memset(m_measure_info.pMappedData, 0xff, filled);
		RequireVulkanSuccess(
		    static_cast<vk::Result>(vmaFlushAllocation(allocator, m_measure_memory, 0, VK_WHOLE_SIZE)),
		    "flush an image to measure");

		const vk::CommandPoolCreateInfo pool_info {.flags = vk::CommandPoolCreateFlagBits::eTransient,
		                                           .queueFamilyIndex = transfer_queue_family};
		vk::CommandPool                 pool = nullptr;
		RequireVulkanSuccess(device.createCommandPool(&pool_info, nullptr, &pool), "create a command pool");
		const vk::CommandBufferAllocateInfo command_info {.commandPool        = pool,
		                                                  .level              = vk::CommandBufferLevel::ePrimary,
		                                                  .commandBufferCount = 1};
		vk::CommandBuffer                   command = nullptr;
		RequireVulkanSuccess(device.allocateCommandBuffers(&command_info, &command), "allocate a command buffer");
		const vk::CommandBufferBeginInfo begin_info {
		    .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
		RequireVulkanSuccess(command.begin(&begin_info), "begin to measure an image");
		constexpr auto          transfer = vk::PipelineStageFlagBits::eTransfer;
		const vk::MemoryBarrier written {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
		                                 .dstAccessMask = vk::AccessFlagBits::eTransferRead |
		                                                  vk::AccessFlagBits::eTransferWrite};
		const vk::ImageMemoryBarrier to_fill {
		    .srcAccessMask       = vk::AccessFlagBits::eTransferWrite,
		    .dstAccessMask       = vk::AccessFlagBits::eTransferWrite,
		    .oldLayout           = vk::ImageLayout::eUndefined,
		    .newLayout           = vk::ImageLayout::eTransferDstOptimal,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .image               = native,
		    .subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, info.mipLevels, 0, 1}};
		command.fillBuffer(over, 0, VK_WHOLE_SIZE, 0);
		command.pipelineBarrier(transfer, transfer, {}, 1, &written, 0, nullptr, 1, &to_fill);
		command.copyBufferToImage(host, native, vk::ImageLayout::eTransferDstOptimal,
		                          static_cast<uint32_t>(levels.size()), levels.data());
		command.pipelineBarrier(transfer, transfer, {}, 1, &written, 0, nullptr, 0, nullptr);
		const vk::BufferCopy whole {.size = size};
		command.copyBuffer(over, host, 1, &whole);
		const vk::MemoryBarrier to_host {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
		                                 .dstAccessMask = vk::AccessFlagBits::eHostRead};
		command.pipelineBarrier(transfer, vk::PipelineStageFlagBits::eHost, {}, 1, &to_host, 0, nullptr, 0,
		                        nullptr);
		RequireVulkanSuccess(command.end(), "end measuring an image");
		vk::Fence                   fence = nullptr;
		const vk::FenceCreateInfo   fence_info {};
		RequireVulkanSuccess(device.createFence(&fence_info, nullptr, &fence), "create a fence");
		const vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
		{
			Common::LockGuard lock(ready_transfer_queue_mutex);
			RequireVulkanSuccess(ready_transfer_queue.submit(1, &submit, fence), "measure an image");
		}
		RequireVulkanSuccess(device.waitForFences(1, &fence, VK_TRUE, UINT64_MAX), "wait for a measured image");
		RequireVulkanSuccess(
		    static_cast<vk::Result>(vmaInvalidateAllocation(allocator, m_measure_memory, 0, VK_WHOLE_SIZE)),
		    "read a measured image");
		const std::span bytes {static_cast<const uint8_t*>(m_measure_info.pMappedData), size};
		const auto      first = static_cast<uint64_t>(
            std::ranges::find_if(bytes, [](uint8_t byte) { return byte != 0; }) - bytes.begin());
		// Taken places at the start of a block can end one byte before `first`, so there is room for two.
		const bool fits = first % alignment == 0 && size - first >= filled &&
		                  first + 2 * (size - first) <= MemoryBlockSize;
		begin = fits ? first : 0;
		device.destroyFence(fence, nullptr);
		device.destroyCommandPool(pool, nullptr);
	}
	device.destroyBuffer(over, nullptr);
	device.destroyImage(native, nullptr);
	if (memory != nullptr) {
		vmaFreeMemory(allocator, memory);
	}
	return begin;
}

uint64_t GraphicContext::FindLevels(const vk::ImageCreateInfo& info, uint32_t first_level) {
	const std::array<uint32_t, 7> kind {static_cast<uint32_t>(info.format),
	                                    info.extent.width,
	                                    info.extent.height,
	                                    info.mipLevels,
	                                    static_cast<uint32_t>(info.usage),
	                                    static_cast<uint32_t>(info.flags),
	                                    first_level};
	auto known = m_levels.find(kind);
	if (known == m_levels.end()) [[unlikely]] {
		const Common::LongFrames::Scope measuring(Common::LongFrames::Part::VideoMemory);
		const auto                      start = std::chrono::steady_clock::now();
		const auto                      begin = MeasureLevels(info, first_level);
		measured_ns += static_cast<uint64_t>(
		    std::chrono::nanoseconds(std::chrono::steady_clock::now() - start).count());
		if (!begin) {
			return 0;
		}
		known = m_levels.emplace(kind, *begin).first;
	}
	return known->second;
}

bool GraphicContext::CreateOverlaidImage(const vk::ImageCreateInfo& info, uint32_t first_level,
                                         VulkanImage& image) {
	if (info.arrayLayers != 1 || info.samples != vk::SampleCountFlagBits::e1 ||
	    first_level >= info.mipLevels) {
		return false;
	}
	const auto begin = FindLevels(info, first_level);
	if (begin == 0) {
		return false;
	}
	vk::Image native = nullptr;
	if (device.createImage(&info, nullptr, &native) != vk::Result::eSuccess) {
		return false;
	}
	auto requirements = static_cast<VkMemoryRequirements>(device.getImageMemoryRequirements(native));
	requirements.size -= begin;
	VmaAllocationCreateInfo alloc_info {};
	alloc_info.preferredFlags = m_texture_device_bytes >= m_texture_device_limit
	                                ? 0
	                                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	uint32_t          type = 0;
	VmaAllocationInfo allocated {};
	const auto        allocate = [&] {
		auto result = vmaFindMemoryTypeIndex(allocator, requirements.memoryTypeBits, &alloc_info, &type);
		if (result != VK_SUCCESS) {
			return result;
		}
		auto pool_alloc = alloc_info;
		pool_alloc.pool = GetTexturePool(type);
		if (pool_alloc.pool == nullptr) {
			return VK_ERROR_OUT_OF_DEVICE_MEMORY;
		}
		// The other levels lie before the place, so what is too near the start of a block does not do. It
		// stays taken until one that does is found.
		std::vector<VmaAllocation> early;
		while ((result = vmaAllocateMemory(allocator, &requirements, &pool_alloc, &image.allocation,
		                                   &allocated)) == VK_SUCCESS &&
		       allocated.offset < begin) {
			early.push_back(image.allocation);
		}
		for (const auto allocation: early) {
			vmaFreeMemory(allocator, allocation);
		}
		return result;
	};
	if (Allocate(allocate) != vk::Result::eSuccess) {
		image.allocation = nullptr;
		device.destroyImage(native, nullptr);
		return false;
	}
	RequireVulkanSuccess(
	    device.bindImageMemory(native, allocated.deviceMemory, allocated.offset - begin),
	    "bind texture memory");
	image.image = native;
	DescribeImage(info, allocated, true, image);
	image.first_level = first_level;
	overlaid_images++;
	return true;
}

bool GraphicContext::CreateImageFromLevel(vk::ImageCreateInfo info, uint32_t first_level,
                                          VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);
	if (OverlaysLevels() && CreateOverlaidImage(info, first_level, image)) [[likely]] {
		return true;
	}
	info.flags |=
	    vk::ImageCreateFlagBits::eSparseBinding | vk::ImageCreateFlagBits::eSparseResidency;
	if (info.arrayLayers != 1 || first_level >= info.mipLevels ||
	    GetImageFormatProperties(info.format, info.imageType, info.tiling, info.usage, info.flags,
	                             nullptr) != vk::Result::eSuccess) {
		return false;
	}
	// NVIDIA's driver already sleeps while it creates the image, for 10 ms and more in a running game.
	const Common::LongFrames::Scope binding(Common::LongFrames::Part::SparseBind);
	vk::Image native = nullptr;
	if (device.createImage(&info, nullptr, &native) != vk::Result::eSuccess) {
		return false;
	}
	const auto fail = [&] {
		device.destroyImage(native, nullptr);
		return false;
	};
	auto       requirements = static_cast<VkMemoryRequirements>(device.getImageMemoryRequirements(native));
	const auto sparse       = device.getImageSparseMemoryRequirements(native);
	if (sparse.size() != 1 || first_level > sparse.front().imageMipTailFirstLod) {
		return fail(); // The skipped levels share the tail's memory.
	}
	const auto& layout  = sparse.front();
	const auto  page    = layout.formatProperties.imageGranularity;
	const auto  tail    = std::min(layout.imageMipTailFirstLod, info.mipLevels);
	uint64_t    size    = 0;
	std::array<vk::SparseImageMemoryBind, 16> levels {};
	EXIT_IF(info.mipLevels > levels.size());
	for (uint32_t level = first_level; level < tail; level++) {
		const vk::Extent3D extent {std::max(info.extent.width >> level, 1u),
		                           std::max(info.extent.height >> level, 1u), 1u};
		levels[level] = {.subresource  = {vk::ImageAspectFlagBits::eColor, level, 0},
		                 .extent       = extent,
		                 .memoryOffset = size};
		size += requirements.alignment * ((extent.width + page.width - 1u) / page.width) *
		        ((extent.height + page.height - 1u) / page.height);
	}
	vk::SparseMemoryBind tail_bind {
	    .resourceOffset = layout.imageMipTailOffset, .size = layout.imageMipTailSize, .memoryOffset = size};
	const bool has_tail = tail < info.mipLevels;
	size += has_tail ? layout.imageMipTailSize : 0;
	requirements.size = size;

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags          = DedicatedFlag(size);
	alloc_info.preferredFlags = m_texture_device_bytes >= m_texture_device_limit
	                                ? 0
	                                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	VmaAllocationInfo allocated {};
	if (Allocate([&] {
		    return vmaAllocateMemory(allocator, &requirements, &alloc_info, &image.allocation,
		                             &allocated);
	    }) != vk::Result::eSuccess) {
		image.allocation = nullptr;
		return fail();
	}
	for (auto& bind: levels) {
		bind.memory = allocated.deviceMemory;
		bind.memoryOffset += allocated.offset;
	}
	tail_bind.memory = allocated.deviceMemory;
	tail_bind.memoryOffset += allocated.offset;
	const vk::SparseImageMemoryBindInfo level_binds {
	    .image = native, .bindCount = tail - std::min(first_level, tail), .pBinds = &levels[first_level]};
	const vk::SparseImageOpaqueMemoryBindInfo tail_binds {
	    .image = native, .bindCount = 1, .pBinds = &tail_bind};
	vk::BindSparseInfo bind_info {.imageOpaqueBindCount = has_tail ? 1u : 0u,
	                              .pImageOpaqueBinds    = &tail_binds,
	                              .imageBindCount       = level_binds.bindCount != 0 ? 1u : 0u,
	                              .pImageBinds          = &level_binds};
	const bool ready = ready_transfer_queue != nullptr; // Its copies never wait for the GPU.
	if (!ready) {
		CommandRecorder::SyncQueue();
	}
	{
		Common::LockGuard lock(ready ? ready_transfer_queue_mutex : queue_mutex);
		if (texture_bind_semaphore == nullptr) [[unlikely]] {
			texture_bind_semaphore = CreateTimeline(device);
		}
		// Binds of one queue may finish in any order, and the semaphore must only count up.
		const uint64_t before = texture_binds.load(std::memory_order_relaxed);
		image.bind            = before + 1u;
		const vk::TimelineSemaphoreSubmitInfo timeline {.waitSemaphoreValueCount   = 1,
		                                                .pWaitSemaphoreValues      = &before,
		                                                .signalSemaphoreValueCount = 1,
		                                                .pSignalSemaphoreValues    = &image.bind};
		bind_info.pNext                = &timeline;
		bind_info.waitSemaphoreCount   = 1;
		bind_info.pWaitSemaphores      = &texture_bind_semaphore;
		bind_info.signalSemaphoreCount = 1;
		bind_info.pSignalSemaphores    = &texture_bind_semaphore;
		RequireVulkanSuccess((ready ? ready_transfer_queue : queue).bindSparse(1, &bind_info, nullptr),
		                     "bind texture memory");
		texture_binds.store(image.bind, std::memory_order_release);
	}

	image.image = native;
	DescribeImage(info, allocated, true, image);
	image.first_level = first_level;
	return true;
}

void GraphicContext::DescribeImage(const vk::ImageCreateInfo& image_info,
                                   const VmaAllocationInfo& allocated, bool texture,
                                   VulkanImage& image) {
	if (texture && IsDeviceLocal(allocated.memoryType)) {
		image.texture_device_bytes = allocated.size;
		m_texture_device_bytes += allocated.size;
	}
	VmaAllocationInfo2 details {};
	vmaGetAllocationInfo2(allocator, image.allocation, &details);
	image.own_memory = details.dedicatedMemory;
	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.flags      = image_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	CommandRecorder::DrainBeforeDestroy();
	Free({.image = image.image, .allocation = image.allocation, .bind = std::exchange(image.bind, 0)});
	m_texture_device_bytes -= std::exchange(image.texture_device_bytes, 0);
	image.image       = nullptr;
	image.allocation  = nullptr;
	image.first_level = 0;
}

void GraphicContext::DeleteBuffer(vk::Buffer buffer, VmaAllocation allocation) {
	EXIT_IF(allocator == nullptr || buffer == nullptr);

	CommandRecorder::DrainBeforeDestroy();
	Free({.buffer = buffer, .allocation = allocation});
}

void GraphicContext::DeleteViews(std::vector<vk::ImageView> views) {
	EXIT_IF(allocator == nullptr);

	CommandRecorder::DrainBeforeDestroy();
	Free({.views = std::move(views)});
}

void GraphicContext::Free(Freed freed) {
	// What is left to free still takes room on the card, and one frame can delete a whole scene.
	constexpr uint64_t MaxFreeingBytes = 128ull << 20u;
	if (freed.allocation != nullptr) [[likely]] {
		VmaAllocationInfo2 info {};
		vmaGetAllocationInfo2(allocator, freed.allocation, &info);
		freed.size = info.allocationInfo.size;
		// Shared blocks may stay. Of system memory, GetCacheMemoryUsage already leaves out what the
		// driver charges to the card.
		freed.device =
		    info.dedicatedMemory && IsDeviceLocal(info.allocationInfo.memoryType) ? freed.size : 0;
	}
	{
		const Common::LongFrames::Scope waiting(Common::LongFrames::Part::VideoMemory);
		std::unique_lock lock(m_free_mutex);
		if (!m_free_thread.joinable()) [[unlikely]] {
			m_free_thread = std::jthread([this](const std::stop_token& stop) { FreeThread(stop); });
		}
		m_free_done.wait(lock, [&] {
			return freed.size == 0 || m_freeing_bytes == 0 ||
			       m_freeing_bytes + freed.size <= MaxFreeingBytes;
		});
		m_freeing_bytes += freed.size;
		m_freeing_device_bytes += freed.device;
		m_to_free.push(std::move(freed));
	}
	m_free_added.notify_one();
	static const bool ahead = !DisabledByEnvironment("KYTY_FREE_THREAD");
	if (!ahead) [[unlikely]] {
		WaitForFrees();
	}
}

void GraphicContext::WaitForFrees() {
	std::unique_lock lock(m_free_mutex);
	m_free_done.wait(lock, [this] { return m_to_free.empty(); });
}

void GraphicContext::WaitForRoom(uint64_t size) {
	if (m_freeing_device_bytes == 0 || !IsOverBudget(static_cast<int64_t>(size))) [[likely]] {
		return;
	}
	const Common::LongFrames::Scope waiting(Common::LongFrames::Part::VideoMemory);
	std::unique_lock lock(m_free_mutex);
	m_free_done.wait(lock, [this] { return m_freeing_device_bytes == 0; });
}

void GraphicContext::FreeThread(const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_Free");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// The GPU thread can wait for it, for a lock of the allocator or for room.
	(void)Common::Thread::SetCurrentPriorityHighest();
#endif
	Common::LongFrames::Watch(Common::LongFrames::Who::Free);
	const CommandRecorder::FinishedWork finished; // Who deleted it waited for the recorder.
	std::unique_lock lock(m_free_mutex);
	// Once stopped, what is left is still freed.
	while (m_free_added.wait(lock, stop, [this] { return !m_to_free.empty(); })) {
		const auto freed = std::move(m_to_free.front());
		lock.unlock();
		const auto start = std::chrono::steady_clock::now();
		{
			const Common::LongFrames::Scope freeing(Common::LongFrames::Part::Free);
			for (const auto view: freed.views) {
				device.destroyImageView(view, nullptr);
			}
			if (freed.bind != 0) {
				// No submission may have waited for it yet.
				const vk::SemaphoreWaitInfo wait {.semaphoreCount = 1,
				                                  .pSemaphores    = &texture_bind_semaphore,
				                                  .pValues        = &freed.bind};
				RequireVulkanSuccess(device.waitSemaphores(&wait, UINT64_MAX), "wait for texture memory");
			}
			if (freed.image != nullptr) {
				vmaDestroyImage(allocator, freed.image, freed.allocation);
			} else if (freed.buffer != nullptr) {
				vmaDestroyBuffer(allocator, freed.buffer, freed.allocation);
			}
		}
		lock.lock();
		if (m_to_free.size() == 1) {
			lock.unlock();
			TrimBlocks();
			lock.lock();
		}
		m_to_free.pop();
		m_freeing_bytes -= freed.size;
		m_freeing_device_bytes -= freed.device;
		m_free_done.notify_all();
		// The driver holds a lock while it frees memory, and this thread would take it again before one that
		// sleeps on it wakes up: the GPU thread waited for several frees in a row, 10 ms and more each.
		if (!m_to_free.empty() && std::chrono::steady_clock::now() - start > std::chrono::milliseconds(1)) {
			lock.unlock();
			Common::Thread::SleepMicro(200);
			lock.lock();
		}
	}
}

} // namespace Libs::Graphics
