#include "graphics/gpu_v2/device/vkDevice.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <tuple>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace Kyty::GpuV2 {

namespace {

bool Fail(std::string* err, std::string text) {
	if (err != nullptr) {
		*err = std::move(text);
	}
	return false;
}

bool Fail(std::string* err, const char* what, VkResult result) {
	return Fail(err, std::string(what) + " failed: VkResult " + std::to_string(static_cast<int>(result)));
}

bool HasExtension(const std::vector<VkExtensionProperties>& extensions, std::string_view name) {
	return std::ranges::any_of(extensions, [&](const auto& e) { return name == e.extensionName; });
}

} // namespace

bool VkDeviceContext::Initialize(const GpuV2Config& cfg, std::string* err) {
	if (m_library != nullptr) {
		return Fail(err, "the Vulkan device is already initialized");
	}
	m_budget_override = static_cast<uint64_t>(cfg.vram_budget_mb) << 20u;
	if (!LoadLoader(err) || !CreateInstance(cfg, err) || !PickPhysicalDevice(err) || !CreateDevice(cfg, err) ||
	    !PickMemoryTypes(err)) {
		Shutdown();
		return false;
	}
	return true;
}

bool VkDeviceContext::InitializeFromExternal(const ExternalVkDevice& ext, const GpuV2Config& cfg,
                                             std::string* err) {
	if (m_library != nullptr) {
		return Fail(err, "the Vulkan device is already initialized");
	}
	if (ext.instance == VK_NULL_HANDLE || ext.physical_device == VK_NULL_HANDLE || ext.device == VK_NULL_HANDLE ||
	    (ext.graphics_queue == VK_NULL_HANDLE && !ext.memory_only)) {
		return Fail(err, "the external device lacks an instance, a device or a graphics queue");
	}
	// Before anything can fail: Shutdown must leave the host's objects alone.
	m_owns_device     = false;
	m_external_lock   = ext.external_queue_lock;
	m_host_ticks      = ext.host_completed_ticks;
	m_budget_override = static_cast<uint64_t>(cfg.vram_budget_mb) << 20u;
	if (!LoadLoader(err)) {
		Shutdown();
		return false;
	}
	m_instance        = ext.instance;
	m_physical_device = ext.physical_device;
	m_device          = ext.device;

	const auto fail = [&](const char* text) {
		Fail(err, text);
		Shutdown();
		return false;
	};
#define KYTY_GPU_V2_LOAD_OPTIONAL(name)                                                                      \
	m_fn.name = reinterpret_cast<PFN_##name>(m_fn.vkGetInstanceProcAddr(m_instance, #name));
#define KYTY_GPU_V2_LOAD(name)                                                                               \
	KYTY_GPU_V2_LOAD_OPTIONAL(name)                                                                          \
	if (m_fn.name == nullptr) {                                                                              \
		return fail("the Vulkan instance has no " #name);                                                    \
	}
	KYTY_GPU_V2_VK_INSTANCE_FUNCTIONS(KYTY_GPU_V2_LOAD)
	if (ext.supports_debug_utils) {
		KYTY_GPU_V2_VK_OPTIONAL_INSTANCE_FUNCTIONS(KYTY_GPU_V2_LOAD_OPTIONAL)
	}
#undef KYTY_GPU_V2_LOAD
#undef KYTY_GPU_V2_LOAD_OPTIONAL
#define KYTY_GPU_V2_LOAD_OPTIONAL(name)                                                                      \
	m_fn.name = reinterpret_cast<PFN_##name>(m_fn.vkGetDeviceProcAddr(m_device, #name));
#define KYTY_GPU_V2_LOAD(name)                                                                               \
	KYTY_GPU_V2_LOAD_OPTIONAL(name)                                                                          \
	if (m_fn.name == nullptr) {                                                                              \
		return fail("the Vulkan device has no " #name);                                                      \
	}
	KYTY_GPU_V2_VK_DEVICE_FUNCTIONS(KYTY_GPU_V2_LOAD)
	KYTY_GPU_V2_VK_OPTIONAL_DEVICE_FUNCTIONS(KYTY_GPU_V2_LOAD_OPTIONAL)
#undef KYTY_GPU_V2_LOAD
#undef KYTY_GPU_V2_LOAD_OPTIONAL

	const auto take = [](auto& entry, auto host) {
		if (host != nullptr) {
			entry = host;
		}
	};
	take(m_fn.vkCmdWriteTimestamp, ext.cmd_write_timestamp);
	take(m_fn.vkCmdResetQueryPool, ext.cmd_reset_query_pool);
	take(m_fn.vkCmdBeginDebugUtilsLabelEXT, ext.cmd_begin_label);
	take(m_fn.vkCmdEndDebugUtilsLabelEXT, ext.cmd_end_label);
	take(m_fn.vkDestroyQueryPool, ext.destroy_query_pool);
	if (!ext.supports_push_descriptors) {
		m_fn.vkCmdPushDescriptorSetKHR = nullptr;
	}
	if (!ext.supports_draw_indirect_count) {
		m_fn.vkCmdDrawIndirectCount = nullptr;
	}
	m_max_push_descriptors = ext.supports_push_descriptors ? ext.max_push_descriptors : 0;
	m_memory_priority      = cfg.enable_memory_priority && ext.supports_memory_priority;
	m_memory_budget        = ext.supports_memory_budget;
	m_descriptor_indexing  = ext.supports_descriptor_indexing;
	m_multi_draw_indirect  = ext.supports_multi_draw_indirect;
	m_draw_indirect_count  = ext.supports_draw_indirect_count;

	m_fn.vkGetPhysicalDeviceProperties(m_physical_device, &m_properties);
	m_fn.vkGetPhysicalDeviceMemoryProperties(m_physical_device, &m_memory);
	uint32_t count = 0;
	m_fn.vkGetPhysicalDeviceQueueFamilyProperties(m_physical_device, &count, nullptr);
	std::vector<VkQueueFamilyProperties> families(count);
	m_fn.vkGetPhysicalDeviceQueueFamilyProperties(m_physical_device, &count, families.data());
	families.resize(count);

	const bool dedicated = cfg.async_compute && ext.has_dedicated_compute && ext.compute_queue != VK_NULL_HANDLE;
	const bool transfer  = ext.transfer_queue != VK_NULL_HANDLE;
	const std::array<std::pair<VkQueue, uint32_t>, 3> queues {{
	    {ext.graphics_queue, ext.graphics_family},
	    {dedicated ? ext.compute_queue : ext.graphics_queue, dedicated ? ext.compute_family : ext.graphics_family},
	    {transfer ? ext.transfer_queue : ext.graphics_queue, transfer ? ext.transfer_family : ext.graphics_family},
	}};
	for (size_t kind = 0; kind < queues.size(); kind++) {
		auto& queue = m_queues[kind];
		std::tie(queue.queue, queue.family) = queues[kind];
		if (queue.family >= families.size()) {
			return fail("the external device names a queue family the card does not have");
		}
		queue.timestamp_bits = families[queue.family].timestampValidBits;
		size_t first         = 0;
		while (queues[first].first != queue.queue) {
			first++;
		}
		queue.mutex = &m_queue_mutexes[first];
		if (std::ranges::find(m_unique_families, queue.family) == m_unique_families.end()) {
			m_unique_families.push_back(queue.family);
		}
	}
	if (!PickMemoryTypes(err)) {
		Shutdown();
		return false;
	}
	return true;
}

bool VkDeviceContext::CreateTimelines(std::string* err) {
	const VkSemaphoreTypeCreateInfo timeline {.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
	                                          .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
	const VkSemaphoreCreateInfo     semaphore {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
	                                           .pNext = &timeline};
	for (auto& t: m_timelines) {
		if (const auto result = m_fn.vkCreateSemaphore(m_device, &semaphore, nullptr, &t.semaphore);
		    result != VK_SUCCESS) {
			t.semaphore = VK_NULL_HANDLE;
			return Fail(err, "vkCreateSemaphore", result);
		}
	}
	return true;
}

void VkDeviceContext::Shutdown() {
	if (m_device != VK_NULL_HANDLE) {
		// They are null when loading the functions of the device failed.
		if (m_owns_device) {
			if (m_fn.vkDeviceWaitIdle != nullptr) {
				WaitIdle();
			}
		} else {
			// The host's queues are not ours to drain: only for what was submitted here.
			for (const auto kind: {QueueKind::Graphics, QueueKind::AsyncCompute}) {
				if (const auto tick = SubmittedTimeline(kind); tick != 0) {
					WaitTimeline(kind, tick);
				}
			}
		}
		for (auto& timeline: m_timelines) {
			if (timeline.semaphore != VK_NULL_HANDLE) {
				m_fn.vkDestroySemaphore(m_device, timeline.semaphore, nullptr);
			}
		}
		if (m_owns_device && m_fn.vkDestroyDevice != nullptr) {
			m_fn.vkDestroyDevice(m_device, nullptr);
		}
	}
	if (m_messenger != VK_NULL_HANDLE) {
		m_fn.vkDestroyDebugUtilsMessengerEXT(m_instance, m_messenger, nullptr);
	}
	if (m_owns_device && m_instance != VK_NULL_HANDLE && m_fn.vkDestroyInstance != nullptr) {
		m_fn.vkDestroyInstance(m_instance, nullptr);
	}
	if (m_library != nullptr) {
#ifdef _WIN32
		FreeLibrary(static_cast<HMODULE>(m_library));
#else
		dlclose(m_library);
#endif
	}
	for (auto& timeline: m_timelines) {
		timeline.semaphore = VK_NULL_HANDLE;
		timeline.submitted = 0;
	}
	m_owns_device          = true;
	m_external_lock        = nullptr;
	m_host_ticks           = nullptr;
	m_library              = nullptr;
	m_fn                   = {};
	m_instance             = VK_NULL_HANDLE;
	m_messenger            = VK_NULL_HANDLE;
	m_physical_device      = VK_NULL_HANDLE;
	m_device               = VK_NULL_HANDLE;
	m_properties           = {};
	m_memory               = {};
	m_queues               = {};
	m_device_local_type    = UINT32_MAX;
	m_host_cached_type     = UINT32_MAX;
	m_memory_budget        = false;
	m_memory_priority      = false;
	m_descriptor_indexing  = false;
	m_multi_draw_indirect  = false;
	m_draw_indirect_count  = false;
	m_draw_first_instance  = false;
	m_dynamic_indexing     = false;
	m_max_push_descriptors = 0;
	m_max_image_heap_slots = 0;
	m_validation           = false;
	m_validation_errors    = 0;
	m_device_lost          = false;
	m_unique_families.clear();
}

bool VkDeviceContext::LoadLoader(std::string* err) {
#ifdef _WIN32
	m_library = LoadLibraryA("vulkan-1.dll");
	if (m_library == nullptr) {
		return Fail(err, "vulkan-1.dll cannot be loaded");
	}
	m_fn.vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
	    reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(m_library), "vkGetInstanceProcAddr")));
#else
	m_library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
	if (m_library == nullptr) {
		return Fail(err, "libvulkan.so.1 cannot be loaded");
	}
	m_fn.vkGetInstanceProcAddr =
	    reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(m_library, "vkGetInstanceProcAddr"));
#endif
	if (m_fn.vkGetInstanceProcAddr == nullptr) {
		return Fail(err, "the Vulkan loader has no vkGetInstanceProcAddr");
	}
#define KYTY_GPU_V2_LOAD(name)                                                                               \
	m_fn.name = reinterpret_cast<PFN_##name>(m_fn.vkGetInstanceProcAddr(VK_NULL_HANDLE, #name));             \
	if (m_fn.name == nullptr) {                                                                              \
		return Fail(err, "the Vulkan loader has no " #name);                                                 \
	}
	KYTY_GPU_V2_VK_GLOBAL_FUNCTIONS(KYTY_GPU_V2_LOAD)
#undef KYTY_GPU_V2_LOAD
	return true;
}

bool VkDeviceContext::CreateInstance(const GpuV2Config& cfg, std::string* err) {
	uint32_t version = 0;
	if (m_fn.vkEnumerateInstanceVersion(&version) != VK_SUCCESS || version < VK_API_VERSION_1_2) {
		return Fail(err, "the Vulkan loader is older than 1.2");
	}

	std::vector<const char*> layers;
	if (cfg.enable_validation) {
		constexpr const char* Validation = "VK_LAYER_KHRONOS_validation";
		uint32_t              count      = 0;
		m_fn.vkEnumerateInstanceLayerProperties(&count, nullptr);
		std::vector<VkLayerProperties> found(count);
		m_fn.vkEnumerateInstanceLayerProperties(&count, found.data());
		found.resize(count);
		m_validation = std::ranges::any_of(
		    found, [&](const auto& layer) { return std::strcmp(layer.layerName, Validation) == 0; });
		if (m_validation) {
			layers.push_back(Validation);
		} else {
			std::fprintf(stderr, "[gpu_v2] %s is not installed, running without it\n", Validation);
		}
	}

	uint32_t count = 0;
	m_fn.vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
	std::vector<VkExtensionProperties> available(count);
	m_fn.vkEnumerateInstanceExtensionProperties(nullptr, &count, available.data());
	available.resize(count);
	std::vector<const char*> extensions;
	const bool               debug_utils = HasExtension(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
	if (debug_utils) {
		extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
	}

	const VkApplicationInfo app {.sType            = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                             .pApplicationName = "gpu_v2",
	                             .pEngineName      = "gpu_v2",
	                             .apiVersion       = VK_API_VERSION_1_2};
	const VkInstanceCreateInfo info {.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo        = &app,
	                                 .enabledLayerCount       = static_cast<uint32_t>(layers.size()),
	                                 .ppEnabledLayerNames     = layers.data(),
	                                 .enabledExtensionCount   = static_cast<uint32_t>(extensions.size()),
	                                 .ppEnabledExtensionNames = extensions.data()};
	if (const auto result = m_fn.vkCreateInstance(&info, nullptr, &m_instance); result != VK_SUCCESS) {
		m_instance = VK_NULL_HANDLE;
		return Fail(err, "vkCreateInstance", result);
	}

#define KYTY_GPU_V2_LOAD_OPTIONAL(name)                                                                      \
	m_fn.name = reinterpret_cast<PFN_##name>(m_fn.vkGetInstanceProcAddr(m_instance, #name));
#define KYTY_GPU_V2_LOAD(name)                                                                               \
	KYTY_GPU_V2_LOAD_OPTIONAL(name)                                                                          \
	if (m_fn.name == nullptr) {                                                                              \
		return Fail(err, "the Vulkan instance has no " #name);                                               \
	}
	KYTY_GPU_V2_VK_INSTANCE_FUNCTIONS(KYTY_GPU_V2_LOAD)
	if (debug_utils) {
		KYTY_GPU_V2_VK_OPTIONAL_INSTANCE_FUNCTIONS(KYTY_GPU_V2_LOAD_OPTIONAL)
	}
#undef KYTY_GPU_V2_LOAD
#undef KYTY_GPU_V2_LOAD_OPTIONAL

	if (m_validation && m_fn.vkCreateDebugUtilsMessengerEXT != nullptr) {
		const VkDebugUtilsMessengerCreateInfoEXT messenger {
		    .sType           = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
		    .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
		                       VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
		    .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
		    .pfnUserCallback = OnDebugMessage,
		    .pUserData       = this};
		if (m_fn.vkCreateDebugUtilsMessengerEXT(m_instance, &messenger, nullptr, &m_messenger) != VK_SUCCESS) {
			m_messenger = VK_NULL_HANDLE;
		}
	}
	return true;
}

VkBool32 VkDeviceContext::OnDebugMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                         VkDebugUtilsMessageTypeFlagsEXT /*types*/,
                                         const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
	const bool error = severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
	if (error) {
		static_cast<VkDeviceContext*>(user)->m_validation_errors.fetch_add(1, std::memory_order_relaxed);
	}
	std::fprintf(stderr, "[gpu_v2] validation %s: %s\n", error ? "error" : "warning", data->pMessage);
	return VK_FALSE;
}

bool VkDeviceContext::PickPhysicalDevice(std::string* err) {
	uint32_t count = 0;
	m_fn.vkEnumeratePhysicalDevices(m_instance, &count, nullptr);
	std::vector<VkPhysicalDevice> devices(count);
	m_fn.vkEnumeratePhysicalDevices(m_instance, &count, devices.data());
	devices.resize(count);

	int best = -1;
	for (const auto candidate: devices) {
		VkPhysicalDeviceProperties properties {};
		m_fn.vkGetPhysicalDeviceProperties(candidate, &properties);
		if (properties.apiVersion < VK_API_VERSION_1_2) {
			continue;
		}
		VkPhysicalDeviceVulkan12Features features12 {
		    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
		VkPhysicalDeviceFeatures2 features {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
		                                    .pNext = &features12};
		m_fn.vkGetPhysicalDeviceFeatures2(candidate, &features);
		const int score = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 2
		                  : properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1
		                                                                                    : 0;
		if (features12.timelineSemaphore == VK_TRUE && score > best) {
			best              = score;
			m_physical_device = candidate;
			m_properties      = properties;
		}
	}
	if (m_physical_device == VK_NULL_HANDLE) {
		return Fail(err, "no device with Vulkan 1.2 and timeline semaphores");
	}
	m_fn.vkGetPhysicalDeviceMemoryProperties(m_physical_device, &m_memory);
	return true;
}

// What the card offers beyond the needed.
void VkDeviceContext::QueryOptional(const GpuV2Config& cfg, bool push, bool priority) {
	VkPhysicalDeviceMemoryPriorityFeaturesEXT memory_priority {
	    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
	VkPhysicalDeviceVulkan12Features features12 {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
	                                             .pNext = priority ? &memory_priority : nullptr};
	VkPhysicalDeviceFeatures2        features {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
	                                           .pNext = &features12};
	m_fn.vkGetPhysicalDeviceFeatures2(m_physical_device, &features);
	m_memory_priority     = cfg.enable_memory_priority && memory_priority.memoryPriority == VK_TRUE;
	m_multi_draw_indirect = features.features.multiDrawIndirect == VK_TRUE;
	m_draw_indirect_count = features12.drawIndirectCount == VK_TRUE;
	m_draw_first_instance = features.features.drawIndirectFirstInstance == VK_TRUE;
	m_dynamic_indexing    = features.features.shaderSampledImageArrayDynamicIndexing == VK_TRUE;
	m_descriptor_indexing = m_dynamic_indexing && features12.runtimeDescriptorArray == VK_TRUE &&
	                        features12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE &&
	                        features12.descriptorBindingPartiallyBound == VK_TRUE &&
	                        features12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE &&
	                        features12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE;

	VkPhysicalDevicePushDescriptorPropertiesKHR push_limits {
	    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR};
	VkPhysicalDeviceVulkan12Properties limits12 {
	    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES, .pNext = push ? &push_limits : nullptr};
	VkPhysicalDeviceProperties2 properties {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
	                                        .pNext = &limits12};
	m_fn.vkGetPhysicalDeviceProperties2(m_physical_device, &properties);
	m_max_push_descriptors = push_limits.maxPushDescriptors;
	const auto& limits     = properties.properties.limits;
	m_max_image_heap_slots =
	    !m_dynamic_indexing     ? 0
	    : m_descriptor_indexing ? std::min({limits12.maxDescriptorSetUpdateAfterBindSampledImages,
	                                        limits12.maxDescriptorSetUpdateAfterBindSamplers,
	                                        limits12.maxPerStageDescriptorUpdateAfterBindSampledImages,
	                                        limits12.maxPerStageDescriptorUpdateAfterBindSamplers,
	                                        limits12.maxPerStageUpdateAfterBindResources})
	                            : std::min({limits.maxDescriptorSetSampledImages, limits.maxDescriptorSetSamplers,
	                                        limits.maxPerStageDescriptorSampledImages,
	                                        limits.maxPerStageDescriptorSamplers, limits.maxPerStageResources});
}

bool VkDeviceContext::CreateDevice(const GpuV2Config& cfg, std::string* err) {
	uint32_t count = 0;
	m_fn.vkGetPhysicalDeviceQueueFamilyProperties(m_physical_device, &count, nullptr);
	std::vector<VkQueueFamilyProperties> families(count);
	m_fn.vkGetPhysicalDeviceQueueFamilyProperties(m_physical_device, &count, families.data());
	families.resize(count);
	const auto find = [&](VkQueueFlags wanted, VkQueueFlags unwanted) {
		for (uint32_t i = 0; i < families.size(); i++) {
			if (families[i].queueCount != 0 && (families[i].queueFlags & wanted) == wanted &&
			    (families[i].queueFlags & unwanted) == 0) {
				return i;
			}
		}
		return UINT32_MAX;
	};
	const uint32_t graphics = find(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, 0);
	if (graphics == UINT32_MAX) {
		return Fail(err, "no queue family for graphics and compute");
	}
	uint32_t compute = cfg.async_compute ? find(VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT) : UINT32_MAX;
	uint32_t transfer = find(VK_QUEUE_TRANSFER_BIT, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT);
	compute           = compute == UINT32_MAX ? graphics : compute;
	transfer          = transfer == UINT32_MAX ? graphics : transfer;

	const std::array<uint32_t, 3> wanted {graphics, compute, transfer};
	for (const auto family: wanted) {
		if (std::ranges::find(m_unique_families, family) == m_unique_families.end()) {
			m_unique_families.push_back(family);
		}
	}
	const float                          priority = 1.0f;
	std::vector<VkDeviceQueueCreateInfo> queues;
	for (const auto family: m_unique_families) {
		queues.push_back({.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		                  .queueFamilyIndex = family,
		                  .queueCount       = 1,
		                  .pQueuePriorities = &priority});
	}

	m_fn.vkEnumerateDeviceExtensionProperties(m_physical_device, nullptr, &count, nullptr);
	std::vector<VkExtensionProperties> available(count);
	m_fn.vkEnumerateDeviceExtensionProperties(m_physical_device, nullptr, &count, available.data());
	available.resize(count);
	std::vector<const char*> extensions;
	const bool               push = HasExtension(available, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
	if (push) {
		extensions.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
	}
	m_memory_budget = HasExtension(available, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
	if (m_memory_budget) {
		extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
	}

	QueryOptional(cfg, push, HasExtension(available, VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME));
	if (m_memory_priority) {
		extensions.push_back(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
	}

	VkPhysicalDeviceMemoryPriorityFeaturesEXT memory_priority {
	    .sType          = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT,
	    .memoryPriority = VK_TRUE};
	const VkBool32                   indexing = m_descriptor_indexing ? VK_TRUE : VK_FALSE;
	VkPhysicalDeviceVulkan12Features features12 {
	    .sType                                         = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
	    .pNext                                         = m_memory_priority ? &memory_priority : nullptr,
	    .drawIndirectCount                             = m_draw_indirect_count ? VK_TRUE : VK_FALSE,
	    .descriptorIndexing                            = VK_FALSE, // Would need features nobody uses.
	    .shaderSampledImageArrayNonUniformIndexing     = indexing,
	    .descriptorBindingSampledImageUpdateAfterBind  = indexing,
	    .descriptorBindingUpdateUnusedWhilePending     = indexing,
	    .descriptorBindingPartiallyBound               = indexing,
	    .runtimeDescriptorArray                        = indexing,
	    .timelineSemaphore                             = VK_TRUE};
	const VkPhysicalDeviceFeatures2 features {
	    .sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
	    .pNext    = &features12,
	    .features = {.multiDrawIndirect                      = m_multi_draw_indirect ? VK_TRUE : VK_FALSE,
	                 .drawIndirectFirstInstance              = m_draw_first_instance ? VK_TRUE : VK_FALSE,
	                 .shaderSampledImageArrayDynamicIndexing = m_dynamic_indexing ? VK_TRUE : VK_FALSE}};
	const VkDeviceCreateInfo info {.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
	                               .pNext                   = &features,
	                               .queueCreateInfoCount    = static_cast<uint32_t>(queues.size()),
	                               .pQueueCreateInfos       = queues.data(),
	                               .enabledExtensionCount   = static_cast<uint32_t>(extensions.size()),
	                               .ppEnabledExtensionNames = extensions.data()};
	if (const auto result = m_fn.vkCreateDevice(m_physical_device, &info, nullptr, &m_device);
	    result != VK_SUCCESS) {
		m_device = VK_NULL_HANDLE;
		return Fail(err, "vkCreateDevice", result);
	}

#define KYTY_GPU_V2_LOAD_OPTIONAL(name)                                                                      \
	m_fn.name = reinterpret_cast<PFN_##name>(m_fn.vkGetDeviceProcAddr(m_device, #name));
#define KYTY_GPU_V2_LOAD(name)                                                                               \
	KYTY_GPU_V2_LOAD_OPTIONAL(name)                                                                          \
	if (m_fn.name == nullptr) {                                                                              \
		return Fail(err, "the Vulkan device has no " #name);                                                 \
	}
	KYTY_GPU_V2_VK_DEVICE_FUNCTIONS(KYTY_GPU_V2_LOAD)
	KYTY_GPU_V2_VK_OPTIONAL_DEVICE_FUNCTIONS(KYTY_GPU_V2_LOAD_OPTIONAL)
	if (!push) {
		m_fn.vkCmdPushDescriptorSetKHR = nullptr;
	}
	if (!m_draw_indirect_count) {
		m_fn.vkCmdDrawIndirectCount = nullptr;
	}
#undef KYTY_GPU_V2_LOAD
#undef KYTY_GPU_V2_LOAD_OPTIONAL

	for (size_t kind = 0; kind < wanted.size(); kind++) {
		auto& queue          = m_queues[kind];
		queue.family         = wanted[kind];
		queue.timestamp_bits = families[wanted[kind]].timestampValidBits;
		// The first kind with this family lends its mutex to the others.
		queue.mutex = &m_queue_mutexes[static_cast<size_t>(std::ranges::find(wanted, wanted[kind]) -
		                                                   wanted.begin())];
		m_fn.vkGetDeviceQueue(m_device, queue.family, 0, &queue.queue);
	}

	return CreateTimelines(err);
}

bool VkDeviceContext::PickMemoryTypes(std::string* err) {
	uint64_t device_size = 0;
	int      host_best   = -1;
	for (uint32_t i = 0; i < m_memory.memoryTypeCount; i++) {
		const auto flags = m_memory.memoryTypes[i].propertyFlags;
		const auto size  = m_memory.memoryHeaps[m_memory.memoryTypes[i].heapIndex].size;
		const auto has   = [flags](VkMemoryPropertyFlags wanted) { return (flags & wanted) == wanted; };
		if (has(VK_MEMORY_PROPERTY_PROTECTED_BIT) || has(VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD)) {
			continue;
		}
		// The first of the largest heap: drivers list the plain type before the mappable one.
		if (has(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && size > device_size) {
			device_size         = size;
			m_device_local_type = i;
		}
		if (has(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
			const int score = (has(VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 4 : 0) +
			                  (has(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? 0 : 2) +
			                  (has(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? 1 : 0);
			if (score > host_best) {
				host_best          = score;
				m_host_cached_type = i;
			}
		}
	}
	return (m_device_local_type != UINT32_MAX && m_host_cached_type != UINT32_MAX) ||
	       Fail(err, "no device-local or no host-visible memory type");
}

VkPhysicalDeviceMemoryBudgetPropertiesEXT VkDeviceContext::QueryBudget() const {
	VkPhysicalDeviceMemoryBudgetPropertiesEXT budget {
	    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
	VkPhysicalDeviceMemoryProperties2 properties {
	    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &budget};
	m_fn.vkGetPhysicalDeviceMemoryProperties2(m_physical_device, &properties);
	return budget;
}

uint64_t VkDeviceContext::VramBudgetBytes() const {
	if (m_budget_override != 0 || m_device_local_type == UINT32_MAX) {
		return m_budget_override;
	}
	const uint32_t heap = m_memory.memoryTypes[m_device_local_type].heapIndex;
	return m_memory_budget ? QueryBudget().heapBudget[heap] : m_memory.memoryHeaps[heap].size;
}

uint64_t VkDeviceContext::VramUsageBytes() const {
	return m_memory_budget && m_device_local_type != UINT32_MAX
	           ? QueryBudget().heapUsage[m_memory.memoryTypes[m_device_local_type].heapIndex]
	           : 0;
}

// The mutex of the queue is held.
bool VkDeviceContext::Submit(QueueKind kind, VkCommandBuffer cmd, uint64_t wait_gfx, uint64_t wait_compute,
                             VkSemaphore signal, uint64_t signal_tick, VkFence fence) {
	std::array<VkSemaphore, 2>          waits {};
	std::array<uint64_t, 2>             values {};
	std::array<VkPipelineStageFlags, 2> stages {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
	                                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
	uint32_t                            count = 0;
	const std::array<uint64_t, 2>       ticks {wait_gfx, wait_compute};
	for (size_t i = 0; i < ticks.size(); i++) {
		if (ticks[i] == 0) {
			continue;
		}
		if (ticks[i] > m_timelines[i].submitted.load(std::memory_order_acquire)) {
			return false; // On a shared queue it would never end.
		}
		waits[count]    = m_timelines[i].semaphore;
		values[count++] = ticks[i];
	}
	const VkTimelineSemaphoreSubmitInfo timeline {
	    .sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
	    .waitSemaphoreValueCount   = count,
	    .pWaitSemaphoreValues      = values.data(),
	    .signalSemaphoreValueCount = signal != VK_NULL_HANDLE ? 1u : 0u,
	    .pSignalSemaphoreValues    = &signal_tick};
	const VkSubmitInfo info {.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                         .pNext                = &timeline,
	                         .waitSemaphoreCount   = count,
	                         .pWaitSemaphores      = waits.data(),
	                         .pWaitDstStageMask    = stages.data(),
	                         .commandBufferCount   = cmd != VK_NULL_HANDLE ? 1u : 0u,
	                         .pCommandBuffers      = &cmd,
	                         .signalSemaphoreCount = signal != VK_NULL_HANDLE ? 1u : 0u,
	                         .pSignalSemaphores    = &signal};
	if (m_external_lock) {
		m_external_lock(kind, true);
	}
	const auto result = m_fn.vkQueueSubmit(m_queues[Index(kind)].queue, 1, &info, fence);
	if (m_external_lock) {
		m_external_lock(kind, false);
	}
	if (result == VK_ERROR_DEVICE_LOST) [[unlikely]] {
		m_device_lost = true;
	}
	return result == VK_SUCCESS;
}

uint64_t VkDeviceContext::SubmitTicked(QueueKind kind, VkCommandBuffer cmd, uint64_t wait_gfx,
                                       uint64_t wait_compute) {
	auto&            timeline = m_timelines[Index(kind)];
	if (timeline.semaphore == VK_NULL_HANDLE) [[unlikely]] {
		return 0; // On the host's device.
	}
	std::scoped_lock lock(*m_queues[Index(kind)].mutex);
	const uint64_t   tick = timeline.submitted.load(std::memory_order_relaxed) + 1;
	if (!Submit(kind, cmd, wait_gfx, wait_compute, timeline.semaphore, tick, VK_NULL_HANDLE)) [[unlikely]] {
		return 0;
	}
	timeline.submitted.store(tick, std::memory_order_release);
	return tick;
}

uint64_t VkDeviceContext::SubmitGraphics(VkCommandBuffer cmd, uint64_t wait_compute_tick) {
	return SubmitTicked(QueueKind::Graphics, cmd, 0, wait_compute_tick);
}

uint64_t VkDeviceContext::SubmitCompute(VkCommandBuffer cmd, uint64_t wait_graphics_tick) {
	return SubmitTicked(QueueKind::AsyncCompute, cmd, wait_graphics_tick, 0);
}

bool VkDeviceContext::SubmitTransfer(VkCommandBuffer cmd, uint64_t wait_gfx_tick, uint64_t wait_compute_tick,
                                     VkFence signal_fence) {
	std::scoped_lock lock(*m_queues[Index(QueueKind::Transfer)].mutex);
	return Submit(QueueKind::Transfer, cmd, wait_gfx_tick, wait_compute_tick, VK_NULL_HANDLE, 0, signal_fence);
}

bool VkDeviceContext::WaitTimeline(QueueKind queue, uint64_t tick, uint64_t timeout_ns) const {
	if (queue == QueueKind::Transfer || m_timelines[Index(queue)].semaphore == VK_NULL_HANDLE) {
		return false;
	}
	const VkSemaphoreWaitInfo info {.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
	                                .semaphoreCount = 1,
	                                .pSemaphores    = &m_timelines[Index(queue)].semaphore,
	                                .pValues        = &tick};
	const VkResult result = m_fn.vkWaitSemaphores(m_device, &info, timeout_ns);
	if (result == VK_ERROR_DEVICE_LOST) [[unlikely]] {
		m_device_lost = true;
	}
	return result == VK_SUCCESS;
}

uint64_t VkDeviceContext::CompletedTimeline(QueueKind queue) const {
	uint64_t value = 0;
	if (queue == QueueKind::Transfer || m_timelines[Index(queue)].semaphore == VK_NULL_HANDLE ||
	    m_fn.vkGetSemaphoreCounterValue(m_device, m_timelines[Index(queue)].semaphore, &value) != VK_SUCCESS) {
		return 0;
	}
	return value;
}

uint64_t VkDeviceContext::SubmittedTimeline(QueueKind queue) const {
	return queue == QueueKind::Transfer ? 0
	                                    : m_timelines[Index(queue)].submitted.load(std::memory_order_acquire);
}

void VkDeviceContext::WaitIdle() const {
	std::scoped_lock lock(m_queue_mutexes[0], m_queue_mutexes[1], m_queue_mutexes[2]);
	if (m_owns_device) {
		m_fn.vkDeviceWaitIdle(m_device);
		return;
	}
	// The host has queues and locks that are unknown here, so only the queues of this object.
	for (const auto kind: {QueueKind::Graphics, QueueKind::AsyncCompute, QueueKind::Transfer}) {
		if (m_external_lock) {
			m_external_lock(kind, true);
		}
		m_fn.vkQueueWaitIdle(Queue(kind));
		if (m_external_lock) {
			m_external_lock(kind, false);
		}
	}
}

VkCommandPool VkDeviceContext::CreateCommandPool(QueueKind queue, VkCommandPoolCreateFlags flags) const {
	const VkCommandPoolCreateInfo info {.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
	                                    .flags            = flags,
	                                    .queueFamilyIndex = Family(queue)};
	VkCommandPool                 pool = VK_NULL_HANDLE;
	return m_fn.vkCreateCommandPool(m_device, &info, nullptr, &pool) == VK_SUCCESS ? pool : VK_NULL_HANDLE;
}

VkCommandBuffer VkDeviceContext::AllocateCommandBuffer(VkCommandPool pool) const {
	const VkCommandBufferAllocateInfo info {.sType       = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                        .commandPool = pool,
	                                        .level       = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	                                        .commandBufferCount = 1};
	VkCommandBuffer                   cmd = VK_NULL_HANDLE;
	return m_fn.vkAllocateCommandBuffers(m_device, &info, &cmd) == VK_SUCCESS ? cmd : VK_NULL_HANDLE;
}

bool VkDeviceContext::RunOneShot(QueueKind queue, const std::function<void(VkCommandBuffer)>& record) {
	const auto pool = CreateCommandPool(queue, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
	if (pool == VK_NULL_HANDLE) {
		return false;
	}
	const VkCommandBufferBeginInfo begin {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	                                      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	const auto                     cmd = AllocateCommandBuffer(pool);
	bool ok = cmd != VK_NULL_HANDLE && m_fn.vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS;
	if (ok) {
		record(cmd);
		ok = m_fn.vkEndCommandBuffer(cmd) == VK_SUCCESS;
	}
	if (ok && queue == QueueKind::Transfer) {
		const VkFenceCreateInfo info {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		VkFence                 fence = VK_NULL_HANDLE;
		ok = m_fn.vkCreateFence(m_device, &info, nullptr, &fence) == VK_SUCCESS;
		ok = ok && SubmitTransfer(cmd, 0, 0, fence) &&
		     m_fn.vkWaitForFences(m_device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
		m_fn.vkDestroyFence(m_device, fence, nullptr);
	} else if (ok) {
		const auto tick = SubmitTicked(queue, cmd, 0, 0);
		ok              = tick != 0 && WaitTimeline(queue, tick);
	}
	m_fn.vkDestroyCommandPool(m_device, pool, nullptr);
	return ok;
}

} // namespace Kyty::GpuV2
