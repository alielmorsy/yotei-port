// The V2 adapter on a device that vulkan.hpp made, as the emulator does it, with validation.
#include "common/emulatorConfig.h"
#include "graphics/gpu_v2/adapter/gpuV2Adapter.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <string>
#include <vector>

static_assert(KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2);

namespace {

using Kyty::GpuV2::GpuV2Adapter;
using Kyty::GpuV2::PushDescriptorMode;
using Kyty::GpuV2::QueueKind;
using Libs::Graphics::GraphicContext;

std::atomic<uint32_t> g_validation_errors {0};

VKAPI_ATTR VkBool32 VKAPI_CALL OnMessage(vk::DebugUtilsMessageSeverityFlagBitsEXT,
                                         vk::DebugUtilsMessageTypeFlagsEXT,
                                         const vk::DebugUtilsMessengerCallbackDataEXT* data, void*) {
	g_validation_errors++;
	std::fprintf(stderr, "validation: %s\n", data->pMessage);
	return VK_FALSE;
}

// The host: an instance, a device with a graphics queue and, where there is one, a compute queue.
class Host {
public:
	~Host() {
		if (graphics.device != nullptr) {
			(void)graphics.device.waitIdle();
			graphics.device.destroy(nullptr);
		}
		if (graphics.debug_messenger != nullptr) {
			graphics.instance.destroyDebugUtilsMessengerEXT(graphics.debug_messenger, nullptr);
		}
		if (graphics.instance != nullptr) {
			graphics.instance.destroy(nullptr);
		}
	}

	bool Create() {
		static vk::detail::DynamicLoader loader;
		VULKAN_HPP_DEFAULT_DISPATCHER.init(
		    loader.getProcAddress<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr"));

		const char*         layer     = "VK_LAYER_KHRONOS_validation";
		const char*         extension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
		vk::ApplicationInfo app {.apiVersion = VK_API_VERSION_1_3};
		vk::InstanceCreateInfo instance_info {.pApplicationInfo        = &app,
		                                      .enabledLayerCount       = 1,
		                                      .ppEnabledLayerNames     = &layer,
		                                      .enabledExtensionCount   = 1,
		                                      .ppEnabledExtensionNames = &extension};
		if (vk::createInstance(&instance_info, nullptr, &graphics.instance) != vk::Result::eSuccess) {
			return false;
		}
		VULKAN_HPP_DEFAULT_DISPATCHER.init(graphics.instance);
		vk::DebugUtilsMessengerCreateInfoEXT messenger {
		    .messageSeverity = vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
		    .messageType     = vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
		    .pfnUserCallback = OnMessage};
		if (graphics.instance.createDebugUtilsMessengerEXT(&messenger, nullptr, &graphics.debug_messenger) !=
		    vk::Result::eSuccess) {
			return false;
		}

		uint32_t         count = 1;
		const auto       found = graphics.instance.enumeratePhysicalDevices(&count, &graphics.physical_device);
		if ((found != vk::Result::eSuccess && found != vk::Result::eIncomplete) || count == 0) {
			return false;
		}
		const auto families = graphics.physical_device.getQueueFamilyProperties();
		for (uint32_t i = 0; i < families.size(); i++) {
			const bool gfx     = static_cast<bool>(families[i].queueFlags & vk::QueueFlagBits::eGraphics);
			const bool compute = static_cast<bool>(families[i].queueFlags & vk::QueueFlagBits::eCompute);
			if (gfx && compute && graphics.queue_family == UINT32_MAX) {
				graphics.queue_family = i;
			}
			if (!gfx && compute && !graphics.has_dedicated_compute_queue) {
				graphics.compute_queue_family        = i;
				graphics.has_dedicated_compute_queue = true;
			}
		}

		const float                            priority = 1.0f;
		std::vector<vk::DeviceQueueCreateInfo> queues;
		queues.push_back({.queueFamilyIndex = graphics.queue_family, .queueCount = 1, .pQueuePriorities = &priority});
		if (graphics.has_dedicated_compute_queue) {
			queues.push_back(
			    {.queueFamilyIndex = graphics.compute_queue_family, .queueCount = 1, .pQueuePriorities = &priority});
		}
		const char*                        push = VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME;
		vk::PhysicalDeviceVulkan12Features features12 {.timelineSemaphore = VK_TRUE};
		vk::DeviceCreateInfo               device_info {.pNext                   = &features12,
		                                                .queueCreateInfoCount    = static_cast<uint32_t>(queues.size()),
		                                                .pQueueCreateInfos       = queues.data(),
		                                                .enabledExtensionCount   = 1,
		                                                .ppEnabledExtensionNames = &push};
		if (graphics.physical_device.createDevice(&device_info, nullptr, &graphics.device) != vk::Result::eSuccess) {
			return false;
		}
		VULKAN_HPP_DEFAULT_DISPATCHER.init(graphics.device);
		graphics.device.getQueue(graphics.queue_family, 0, &graphics.queue);
		if (graphics.has_dedicated_compute_queue) {
			graphics.device.getQueue(graphics.compute_queue_family, 0, &graphics.compute_queue);
		} else {
			graphics.compute_queue_family = graphics.queue_family;
			graphics.compute_queue        = graphics.queue;
		}
		graphics.max_push_descriptors = 32;
		return true;
	}

	// One command buffer of `queue` with what `record` puts into it, submitted and waited for. `routed`: the
	// command recorder's worker records and submits it.
	template <typename Record>
	bool Run(QueueKind kind, GpuV2Adapter& adapter, uint64_t tick, Record&& record, bool routed = false) {
		const bool      async  = kind == QueueKind::AsyncCompute;
		const uint32_t  family = async ? graphics.compute_queue_family : graphics.queue_family;
		const vk::Queue queue  = async ? graphics.compute_queue : graphics.queue;

		vk::CommandPool           pool = nullptr;
		vk::CommandPoolCreateInfo pool_info {.queueFamilyIndex = family};
		if (graphics.device.createCommandPool(&pool_info, nullptr, &pool) != vk::Result::eSuccess) {
			return false;
		}
		vk::CommandBuffer             cmd = nullptr;
		vk::CommandBufferAllocateInfo allocate {.commandPool        = pool,
		                                        .level              = vk::CommandBufferLevel::ePrimary,
		                                        .commandBufferCount = 1};
		bool ok = graphics.device.allocateCommandBuffers(&allocate, &cmd) == vk::Result::eSuccess;
		if (ok) {
			if (routed) {
				Libs::Graphics::CommandRecorder::Route(cmd);
			}
			vk::CommandBufferBeginInfo begin {};
			ok = cmd.begin(&begin) == vk::Result::eSuccess;
		}
		if (ok) {
			const auto raw = static_cast<VkCommandBuffer>(cmd);
			adapter.BeginCommandBuffer(kind, raw);
			record(raw);
			adapter.EndCommandBuffer(kind, raw);
			ok = cmd.end() == vk::Result::eSuccess;
			bool                   submitted = false;
			const QueuedSubmission work {queue, cmd, &submitted};
			if (ok && routed) {
				Libs::Graphics::CommandRecorder::EnqueueSubmit(&SubmitOne, &work, sizeof(work));
				Libs::Graphics::CommandRecorder::SyncQueue();
			} else if (ok) {
				SubmitOne(&work);
			}
			ok = ok && submitted && queue.waitIdle() == vk::Result::eSuccess;
			adapter.SetSubmittedTick(kind, raw, ok ? tick : 0);
		}
		graphics.device.destroyCommandPool(pool, nullptr);
		return ok;
	}

	GraphicContext graphics;

private:
	struct QueuedSubmission {
		vk::Queue         queue;
		vk::CommandBuffer cmd;
		bool*             submitted;
	};
	static void SubmitOne(const void* data) {
		QueuedSubmission work;
		std::memcpy(&work, data, sizeof(work));
		vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &work.cmd};
		*work.submitted = work.queue.submit(1, &submit, nullptr) == vk::Result::eSuccess;
	}
};

std::string Report(GpuV2Adapter& adapter) {
	// Not std::tmpfile: on Windows it writes to the root of the drive, which needs rights.
	const auto path = std::filesystem::temp_directory_path() /
	                  ("kyty_gpu_v2_report_" +
	                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".txt");
	std::FILE* file = std::fopen(path.string().c_str(), "w+b");
	if (file == nullptr) {
		return "cannot open " + path.string();
	}
	adapter.PrintReport(file, 1);
	std::string text(static_cast<size_t>(std::ftell(file)), '\0');
	std::rewind(file);
	text.resize(std::fread(text.data(), 1, text.size(), file));
	std::fclose(file);
	std::error_code error;
	std::filesystem::remove(path, error);
	return text;
}

class GpuV2AdapterTest: public ::testing::Test {
protected:
	void SetUp() override {
		g_validation_errors = 0;
		Config::Initialize();
		Config::Load({.printf_direction = Config::LogDirection::Silent});
	}
	// The host of a test is gone here.
	void TearDown() override {
		Config::Shutdown();
		EXPECT_EQ(g_validation_errors.load(), 0u);
	}
};

TEST_F(GpuV2AdapterTest, TimelinePushFilterCoherenceAndShutdownOnAHostDevice) {
	auto cfg                 = Config::GetGpuBackendConfig();
	cfg.gpu_profile_groups   = true;
	cfg.gpu_debug_labels     = true;
	cfg.push_descriptor_mode = PushDescriptorMode::Verify;

	Host host;
	ASSERT_TRUE(host.Create());

	GpuV2Adapter adapter;
	std::string  error;
	ASSERT_TRUE(adapter.Initialize(host.graphics, cfg, &error)) << error;
	ASSERT_TRUE(adapter.IsReady());
	adapter.LogStartupBanner();

	adapter.BeginFrame(0);
	for (const auto kind: {QueueKind::Graphics, QueueKind::AsyncCompute}) {
		ASSERT_TRUE(host.Run(kind, adapter, 1, [&](VkCommandBuffer cmd) {
			// Two calls of one pass are timed as one span.
			for (int i = 0; i < 2; i++) {
				adapter.EndSpan(kind, cmd, adapter.BeginSpan(kind, cmd, 7, 0xabc, "pass"));
			}
		}));
	}
	adapter.CollectTimeline(1, 1);
	const auto timed = Report(adapter);
	EXPECT_NE(timed.find("frames=1 "), std::string::npos) << timed;
	EXPECT_NE(timed.find("droppedCommandBuffers=0 droppedSpans=0"), std::string::npos) << timed;
	EXPECT_NE(timed.find("gfx   pass=7"), std::string::npos) << timed;
	EXPECT_NE(timed.find("async pass=7"), std::string::npos) << timed;
	EXPECT_NE(timed.find("count=1 "), std::string::npos) << timed;
	EXPECT_EQ(timed.find("count=2 "), std::string::npos) << timed;

	// Only looked at, never pushed: made-up handles do.
	const auto cmd    = reinterpret_cast<VkCommandBuffer>(uintptr_t {1});
	const auto layout = reinterpret_cast<VkPipelineLayout>(uintptr_t {2});
	const VkDescriptorImageInfo image {.sampler     = VK_NULL_HANDLE,
	                                   .imageView   = reinterpret_cast<VkImageView>(uintptr_t {3}),
	                                   .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
	const VkWriteDescriptorSet  write {.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	                                   .descriptorCount = 1,
	                                   .descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
	                                   .pImageInfo      = &image};
	std::vector<VkWriteDescriptorSet> out;
	EXPECT_TRUE(adapter.FilterPushWrites(cmd, false, layout, &write, 1, out)); // Not begun: everything.
	EXPECT_TRUE(adapter.FilterPushWrites(cmd, false, layout, &write, 1, out));
	adapter.OnCommandBufferBegin(cmd);
	EXPECT_TRUE(adapter.FilterPushWrites(cmd, false, layout, &write, 1, out));
	EXPECT_FALSE(adapter.FilterPushWrites(cmd, false, layout, &write, 1, out));
	adapter.InvalidatePushState(cmd, false);
	EXPECT_TRUE(adapter.FilterPushWrites(cmd, false, layout, &write, 1, out));
	const auto pushed = Report(adapter);
	EXPECT_NE(pushed.find("skipped=1 mismatches=0"), std::string::npos) << pushed;

	constexpr uint64_t Page = 0x100000;
	adapter.OnMapMemory(Page, 0x1000);
	adapter.OnGpuWrite(Page, 64, QueueKind::Graphics, 1);
	EXPECT_FALSE(adapter.IsPageSafeToExpose(Page, 0x1000));
	adapter.OnGpuComplete(QueueKind::Graphics, 1);
	adapter.OnCpuWrite(Page, 64);
	EXPECT_TRUE(adapter.IsPageSafeToExpose(Page, 0x1000));
	adapter.OnGpuWrite(Page, 64, QueueKind::AsyncCompute, 2);
	adapter.OnUnmapMemory(Page, 0x1000);
	EXPECT_TRUE(adapter.IsPageSafeToExpose(Page, 0x1000));

	adapter.Shutdown();
	EXPECT_FALSE(adapter.IsReady());
	// The device is the host's and lives on.
	ASSERT_TRUE(host.Run(QueueKind::Graphics, adapter, 2, [](VkCommandBuffer) {}));
	ASSERT_TRUE(adapter.Initialize(host.graphics, cfg, &error)) << error;
	adapter.Shutdown();
}

TEST_F(GpuV2AdapterTest, TimelineThroughTheCommandRecorder) {
	auto cfg               = Config::GetGpuBackendConfig();
	cfg.gpu_profile_groups = true;
	cfg.gpu_debug_labels   = true;

	Host host;
	ASSERT_TRUE(host.Create());
	// Before the adapter, which takes the dispatcher's functions.
	Libs::Graphics::CommandRecorder::Install();
	{
		GpuV2Adapter adapter;
		std::string  error;
		EXPECT_TRUE(adapter.Initialize(host.graphics, cfg, &error)) << error;
		adapter.BeginFrame(0);
		EXPECT_TRUE(host.Run(
		    QueueKind::Graphics, adapter, 1,
		    [&](VkCommandBuffer cmd) {
			    adapter.EndSpan(QueueKind::Graphics, cmd,
			                    adapter.BeginSpan(QueueKind::Graphics, cmd, 7, 0xabc, "pass"));
		    },
		    true));
		adapter.CollectTimeline(1, 0);
		const auto timed = Report(adapter);
		EXPECT_NE(timed.find("droppedCommandBuffers=0 droppedSpans=0"), std::string::npos) << timed;
		EXPECT_NE(timed.find("gfx   pass=7"), std::string::npos) << timed;
	}
	Libs::Graphics::CommandRecorder::Shutdown();
}

TEST_F(GpuV2AdapterTest, WithoutAsyncComputeEveryQueueLockIsTheGraphicsOne) {
	auto cfg               = Config::GetGpuBackendConfig();
	cfg.gpu_profile_groups = true;

	Host host;
	ASSERT_TRUE(host.Create());
	if (!host.graphics.has_dedicated_compute_queue) {
		GTEST_SKIP() << "the card has no separate compute queue";
	}
	cfg.async_compute = true;
	EXPECT_EQ(&GpuV2Adapter::QueueMutex(host.graphics, cfg, QueueKind::AsyncCompute),
	          &host.graphics.compute_queue_mutex);
	cfg.async_compute = false;
	EXPECT_EQ(&GpuV2Adapter::QueueMutex(host.graphics, cfg, QueueKind::AsyncCompute), &host.graphics.queue_mutex);

	GpuV2Adapter adapter;
	std::string  error;
	ASSERT_TRUE(adapter.Initialize(host.graphics, cfg, &error)) << error;
	EXPECT_TRUE(host.Run(QueueKind::Graphics, adapter, 1, [](VkCommandBuffer) {}));
	adapter.CollectTimeline(1, 0);
	adapter.Shutdown();
}

TEST_F(GpuV2AdapterTest, MoreCommandBuffersThanSlotsAskTheHostForItsTicks) {
	auto cfg               = Config::GetGpuBackendConfig();
	cfg.gpu_profile_groups = true;

	Host host;
	ASSERT_TRUE(host.Create());
	uint64_t     submitted = 0;
	uint32_t     asked     = 0;
	GpuV2Adapter adapter;
	std::string  error;
	ASSERT_TRUE(adapter.Initialize(host.graphics, cfg, &error, [&](uint64_t& gfx_done, uint64_t& compute_done) {
		asked++;
		gfx_done     = submitted; // Run waits for each.
		compute_done = 0;
	})) << error;
	for (uint64_t tick = 1; tick <= 600; tick++) {
		ASSERT_TRUE(host.Run(QueueKind::Graphics, adapter, tick, [](VkCommandBuffer) {}));
		submitted = tick;
	}
	EXPECT_GT(asked, 0u);
	const auto timed = Report(adapter);
	EXPECT_NE(timed.find("droppedCommandBuffers=0 "), std::string::npos) << timed;
	adapter.Shutdown();
}

} // namespace

int main(int argc, char** argv) {
	::testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
