#include "common/emulatorConfig.h"
#include "common/frameLatency.h"
#include "common/longFrames.h"
#include "graphics/host_gpu/renderer/upscaler/frameGeneration.h"
#include "graphics/host_gpu/renderer/upscaler/hudlessPass.h"
#include "graphics/presentation/framePacing.h"

#include <SDL3/SDL_loadso.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// The shader-compile HUD, which creating a feature reports to, is not part of these tests.
namespace Libs::Graphics {
void BeginLiveShaderCompile(uint64_t, bool) noexcept {}
void EndLiveShaderCompile(uint32_t, bool) noexcept {}
} // namespace Libs::Graphics

namespace {

using namespace Libs::Graphics;
using namespace std::chrono_literals;
using Step = FrameGenerationLimit::Step;
using Time = FrameSchedule::Clock::time_point;

// Shows each frame at the first moment of the presenting thread, which looks every millisecond and at each vblank,
// that is due. ready: when a frame is, given when the one before was shown.
template <typename Ready>
std::vector<std::chrono::microseconds> Shown(size_t count, Ready&& ready) {
	constexpr std::chrono::microseconds        period {16'667};
	std::vector<std::chrono::microseconds>     shown;
	std::chrono::microseconds                  now {0}, vblank {0}, last {-1'000'000};
	while (shown.size() < count) {
		const bool at_vblank = now >= vblank;
		vblank += at_vblank ? period : 0us;
		if (now >= ready(shown.size(), last) && IsFlipDue(now - last, period, period, at_vblank)) {
			shown.push_back(last = now);
		}
		now = std::min(now + 1ms, std::max(vblank, now + 1us));
	}
	return shown;
}

TEST(FlipPacing, ALateFlipDoesNotWaitForAVblank) {
	constexpr std::array gaps {35ms, 42ms, 38ms, 45ms, 36ms, 44ms, 40ms};
	std::vector<std::chrono::microseconds> made {0us};
	for (size_t i = 0; i < 70; ++i) made.push_back(made.back() + gaps[i % gaps.size()]);
	const auto shown = Shown(made.size(), [&](size_t frame, auto) { return made[frame]; });
	for (size_t i = 0; i < shown.size(); ++i) {
		EXPECT_GE(shown[i], made[i]) << i;
		EXPECT_LE(shown[i], made[i] + 1ms) << i;
	}
}

TEST(FlipPacing, FastFramesKeepToTheVblanks) {
	// Ready at once, after one that was late by half a period.
	const auto shown = Shown(121, [](size_t frame, auto) { return frame == 0 ? 8000us : 0us; });
	for (size_t i = 1; i < shown.size(); ++i) {
		EXPECT_GE(shown[i] - shown[i - 1], 14ms) << i;
		EXPECT_LE(shown[i] - shown[i - 1], 18ms) << i;
	}
	EXPECT_GE(shown.back() - shown.front(), 1980ms); // Never more than 60 in a second for long.
	EXPECT_LE(shown.back() - shown.front(), 2040ms);
}

// The same with display.maxFps, whose beat goes in front. when_ready: display.flipsWhenReady.
template <typename Ready>
std::vector<std::chrono::microseconds> ShownOnBeat(size_t count, int fps, bool when_ready, Ready&& ready) {
	constexpr std::chrono::microseconds    period {16'667};
	const auto                             step = when_ready ? period / 4 : period;
	std::vector<std::chrono::microseconds> shown;
	std::chrono::microseconds              now {0}, vblank {0}, last {-1'000'000};
	FlipBeat                               beat;
	while (shown.size() < count) {
		const bool at_vblank = now >= vblank;
		vblank += at_vblank ? period : 0us;
		const Time time {now + 1h};
		if ((when_ready || at_vblank) && now >= ready(shown.size()) && beat.IsDue(time, step) &&
		    IsFlipDue(now - last, period, period, at_vblank)) {
			beat.Note(time, 1'000'000us / fps, step);
			shown.push_back(last = now);
		}
		now = std::min(now + 1ms, std::max(vblank, now + 1us));
	}
	return shown;
}

TEST(FlipPacing, ALimitSpacesFramesEvenly) {
	for (const int fps: {30, 34, 45, 60}) {
		const auto shown = ShownOnBeat(200, fps, true, [](size_t) { return 0us; });
		const auto gap   = 1'000'000us / fps;
		for (size_t i = 2; i < shown.size(); ++i) {
			EXPECT_GE(shown[i] - shown[i - 1], gap - 2100us) << fps << ' ' << i;
			EXPECT_LE(shown[i] - shown[i - 1], gap + 2100us) << fps << ' ' << i;
		}
		EXPECT_NEAR(static_cast<double>((shown.back() - shown.front()).count()) / 199.0,
		            static_cast<double>(gap.count()), 60.0) << fps;
	}
	// Only at vblanks: every second one for 30, and no more than asked for in between.
	const auto half = ShownOnBeat(100, 30, false, [](size_t) { return 0us; });
	for (size_t i = 1; i < half.size(); ++i) {
		EXPECT_NEAR(static_cast<double>((half[i] - half[i - 1]).count()), 33'334.0, 2.0) << i;
	}
	const auto between = ShownOnBeat(200, 34, false, [](size_t) { return 0us; });
	EXPECT_NEAR(199e6 / static_cast<double>((between.back() - between.front()).count()), 34.0, 0.3);
}

TEST(FlipPacing, ALateFrameStartsANewBeat) {
	// One frame is ready 20 ms after its turn; the ones behind it do not rush to catch up.
	const auto shown = ShownOnBeat(6, 34, true, [](size_t frame) { return frame == 3 ? 108ms : 0ms; });
	EXPECT_GE(shown[3], 108ms);
	EXPECT_LE(shown[3], 109ms);
	EXPECT_GE(shown[4] - shown[3], 27ms);
	EXPECT_GE(shown[5] - shown[4], 27ms);
}

TEST(FrameGenerationLimit, KeepsToThePercentage) {
	for (uint32_t percent = 1; percent <= 100; ++percent) {
		FrameGenerationLimit limit(percent);
		uint32_t             generated = 0;
		for (uint32_t real = 1; real <= 1000; ++real) {
			const auto planned = limit.Plan(true);
			const auto step    = limit.Next(true, true);
			ASSERT_EQ(step, planned);
			generated += step == Step::Generate ? 1 : 0;
			ASSERT_LE(generated * 100, real * percent) << percent << " % after " << real;
		}
		EXPECT_GE(generated, 1000 * percent / 100 - 1) << percent;
	}
}

TEST(FrameGenerationLimit, TwentyPercentFillsEveryFifthGapAndRecordsTheFrameBefore) {
	FrameGenerationLimit limit(20);
	for (int round = 0; round < 3; ++round) {
		for (const auto step: {Step::None, Step::None, Step::None, Step::Record, Step::Generate}) {
			EXPECT_EQ(limit.Next(true, true), step) << round;
		}
	}
}

TEST(FrameGenerationLimit, FillsNoGapWithoutInputsOrAcrossABreak) {
	FrameGenerationLimit limit(100);
	EXPECT_EQ(limit.Next(true, true), Step::Record);
	EXPECT_EQ(limit.Next(true, true), Step::Generate);
	EXPECT_EQ(limit.Next(true, false), Step::Record); // A cut.
	EXPECT_EQ(limit.Next(true, true), Step::Generate);
	EXPECT_EQ(limit.Next(false, true), Step::None); // A menu.
	EXPECT_EQ(limit.Next(true, true), Step::Record);
	EXPECT_EQ(limit.Next(true, true), Step::Generate);

	// Gaps left empty in a long menu are not made up for.
	FrameGenerationLimit slow(20);
	for (int i = 0; i < 100; ++i) {
		EXPECT_EQ(slow.Next(false, true), Step::None);
	}
	int generated = 0;
	for (int i = 0; i < 10; ++i) {
		generated += slow.Next(true, true) == Step::Generate ? 1 : 0;
	}
	EXPECT_LE(generated, 3);
}

// Shown minus depicted time must not change, or motion changes its speed.
TEST(FrameSchedule, EveryPictureIsShownTheSameTimeAfterItsMoment) {
	for (const uint32_t percent: {20u, 50u, 100u}) {
		FrameGenerationLimit limit(percent);
		FrameSchedule        schedule;
		const Time           start = Time {} + 1h;
		for (int i = 0; i < 40; ++i) {
			const auto now   = start + i * 80ms;
			const bool made  = limit.Next(true, true) == Step::Generate;
			const auto times = schedule.Arrive(now, true, made);
			if (i < 2) {
				continue; // The delay is not known yet.
			}
			EXPECT_EQ(times.real - now, 40ms);
			ASSERT_EQ(times.generated.has_value(), made);
			if (made) {
				EXPECT_EQ(*times.generated, now); // Depicts now - 40 ms.
			}
		}
	}
}

TEST(FrameSchedule, StaysInOrderWithUnevenFrames) {
	FrameSchedule schedule;
	Time          now   = Time {} + 1h;
	Time          shown = now;
	for (const auto gap: {33ms, 33ms, 90ms, 20ms, 5ms, 60ms, 95ms, 16ms, 400ms, 33ms, 33ms}) {
		now += gap;
		const auto times = schedule.Arrive(now, true, true);
		EXPECT_GE(times.real, now);
		EXPECT_LE(times.real, std::max(now + 50ms, shown));
		EXPECT_GE(times.real, shown);
		if (times.generated) {
			EXPECT_LE(gap, 100ms);
			EXPECT_GE(*times.generated, now);
			EXPECT_GE(*times.generated, shown);
			EXPECT_LT(*times.generated, times.real);
		}
		shown = times.real;
	}
}

TEST(FrameSchedule, SplitsLongAndShortGapsInHalves) {
	FrameSchedule schedule;
	Time          now = Time {} + 1h, shown {};
	for (int i = 0; i < 40; ++i) {
		now += i % 2 == 0 ? 46ms : 28ms;
		const auto times = schedule.Arrive(now, true, true);
		if (i > 4) {
			ASSERT_TRUE(times.generated.has_value());
			const auto before = *times.generated - shown, after = times.real - *times.generated;
			EXPECT_LE(before - after, 3ms) << i;
			EXPECT_LE(after - before, 3ms) << i;
		}
		shown = times.real;
	}
}

TEST(FrameSchedule, FollowsTheSceneWhereFramesArriveUnevenly) {
	FrameSchedule schedule;
	const Time    start = Time {} + 1h;
	Time          shown {};
	constexpr std::array late {0ms, 7ms, 2ms, 9ms, 4ms, 0ms, 8ms, 1ms};
	auto          moment = 0ms;
	for (int i = 0; i < 200; ++i) {
		const auto scene = i % 3 == 0 ? 36ms : 32ms;
		moment += scene;
		const auto now   = start + moment + late[i % late.size()];
		const auto times = schedule.Arrive(now, true, true, scene);
		EXPECT_GE(times.real, now) << i;
		EXPECT_LE(times.real, now + 45ms) << i;
		if (i > 40) {
			// The steps on the screen are those of the scene, though the frames come up to 9 ms apart from them.
			EXPECT_LE(std::chrono::abs(times.real - shown - scene), 2ms) << i;
			ASSERT_TRUE(times.generated.has_value()) << i;
			EXPECT_GE(*times.generated, now) << i;
		}
		shown = times.real;
	}
}

TEST(FrameSchedule, IgnoresStepsThatAreNotTheTime) {
	// 80 ms per frame, while the scene moves on by its longest step.
	FrameSchedule with, without;
	Time          now = Time {} + 1h;
	for (int i = 0; i < 100; ++i) {
		now += 80ms;
		const auto a = with.Arrive(now, true, true, 45ms), b = without.Arrive(now, true, true);
		if (i > 40) {
			EXPECT_EQ(a.real, b.real) << i;
			EXPECT_EQ(a.generated, b.generated) << i;
		}
	}
}

TEST(FrameSchedule, ShowsFramesWithoutMotionVectorsAtOnce) {
	FrameSchedule schedule;
	Time          now = Time {} + 1h;
	for (int i = 0; i < 5; ++i) {
		(void)schedule.Arrive(now += 33ms, true, false);
	}
	const auto times = schedule.Arrive(now += 33ms, false, true);
	EXPECT_EQ(times.real, now);
	EXPECT_FALSE(times.generated.has_value());
}

namespace Latency = Common::FrameLatency;

struct FakeDriver final: Latency::Driver {
	std::vector<std::pair<uint64_t, bool>>              begun;
	std::vector<std::pair<Latency::Mark, uint64_t>>     marks;
	bool                                                limit = false;

	bool Begin(uint64_t frame, bool may_wait) override {
		begun.emplace_back(frame, may_wait);
		return limit;
	}
	void Note(Latency::Mark mark, uint64_t frame) override { marks.emplace_back(mark, frame); }
};

// The thread that runs it is the game's frame thread from the first frame end on.
class FrameLatency: public testing::Test {
protected:
	void TearDown() override { Latency::Stop(); }
	static void EndFrame() {
		Common::LongFrames::Watch(Common::LongFrames::Who::Game);
		Latency::OnFrameEnd();
	}
	static void RunFlip(uint64_t frame) {
		(void)Latency::Flip(frame);
		const auto tag = Latency::NextSubmission();
		Latency::BeforeSubmit(tag);
		Latency::AfterSubmit(tag);
	}
	FakeDriver m_driver;
};

TEST_F(FrameLatency, TheGameWaitsOncePerFrameAndOnlyOnItsFrameThread) {
	Latency::Start(&m_driver, "test");
	Latency::OnInput(); // Of a thread that has ended no frame yet.
	EXPECT_TRUE(m_driver.begun.empty());
	for (uint64_t frame = 1; frame <= 3; ++frame) {
		EndFrame();
		std::thread([] { Latency::OnInput(); }).join();
		for (int read = 0; read < 4; ++read) Latency::OnInput(); // Ghost of Yotei reads four ports.
		EXPECT_EQ(m_driver.begun.size(), frame);
		EXPECT_EQ(m_driver.begun.back(), std::pair(frame, true));
		EXPECT_EQ(Latency::Started(), frame);
		RunFlip(frame);
	}
	using enum Latency::Mark;
	const std::vector<std::pair<Latency::Mark, uint64_t>> expected {
	    {SimulationStart, 1}, {InputSample, 1}, {RenderSubmitStart, 1}, {RenderSubmitEnd, 1}, {SimulationEnd, 1},
	    {SimulationStart, 2}, {InputSample, 2}, {RenderSubmitStart, 2}, {RenderSubmitEnd, 2}, {SimulationEnd, 2},
	    {SimulationStart, 3}, {InputSample, 3}, {RenderSubmitStart, 3}, {RenderSubmitEnd, 3}};
	EXPECT_EQ(m_driver.marks, expected);
}

TEST_F(FrameLatency, NothingWaitsWhereNoNewPictureComes) {
	Latency::Start(&m_driver, "test");
	for (int frame = 0; frame < 10; ++frame) {
		EndFrame();
		Latency::OnInput();
	}
	EXPECT_EQ(m_driver.begun.size(), 10u);
	EXPECT_TRUE(m_driver.begun[3].second);
	EXPECT_FALSE(m_driver.begun[4].second);
	EXPECT_FALSE(m_driver.begun[9].second);
	RunFlip(10);
	EndFrame();
	Latency::OnInput();
	EXPECT_TRUE(m_driver.begun.back().second);
}

TEST_F(FrameLatency, OffDoesNothing) {
	EndFrame();
	Latency::OnInput();
	Latency::OnPresented(1);
	EXPECT_FALSE(Latency::Active());
	EXPECT_EQ(Latency::RecentMs(), 0.0);
	EXPECT_TRUE(m_driver.begun.empty() && m_driver.marks.empty());
}

TEST_F(FrameLatency, MeasuresEachFrameOnceAlsoWithoutADriver) {
	Latency::Start(nullptr, "off");
	EndFrame();
	Latency::OnInput();
	EXPECT_EQ(Latency::TakePage(), "");
	std::this_thread::sleep_for(20ms);
	Latency::OnPresented(0); // A picture that belongs to no frame, or one shown again.
	Latency::OnPresented(1);
	Latency::OnPresented(65); // Never begun, at the same place of the ring.
	EXPECT_GE(Latency::RecentMs(), 19.0);
	EXPECT_NE(Latency::TakePage().find(" 1 frames"), std::string::npos);
	EXPECT_EQ(Latency::TakePage(), "");
	EXPECT_NE(Latency::SummaryText().find("off: "), std::string::npos);
	EXPECT_EQ(Latency::SummaryText().find("held back"), std::string::npos);
}

TEST_F(FrameLatency, TheTimeLimitIsCounted) {
	m_driver.limit = true;
	Latency::Start(&m_driver, "on");
	EndFrame();
	Latency::OnInput();
	Latency::OnPresented(1);
	EXPECT_NE(Latency::SummaryText().find("1 times up to the limit"), std::string::npos);
}

TEST(SubmissionOrder, SubmissionsBelongToTheNextFlip) {
	using Latency::Tag;
	const auto is = [](const Tag& tag, uint64_t frame, bool first, bool last) {
		return tag.frame == frame && tag.first == first && tag.last == last;
	};
	Latency::SubmissionOrder order;
	EXPECT_TRUE(is(order.Next(0), 0, false, false)) << "before the first controller read";
	EXPECT_TRUE(is(order.Next(1), 1, true, false));
	EXPECT_TRUE(is(order.Next(2), 1, false, false)) << "early lists of frame 2 go before the flip of frame 1";
	EXPECT_EQ(order.Flip(1), 1u);
	EXPECT_TRUE(is(order.Next(2), 1, false, true));
	EXPECT_TRUE(is(order.Next(2), 2, true, false));
	EXPECT_EQ(order.Flip(2), 2u);
	EXPECT_TRUE(is(order.Next(2), 2, false, true));
	EXPECT_TRUE(is(order.Next(2), 2, false, false)) << "the game has not begun frame 3";
	EXPECT_EQ(order.Flip(2), 0u) << "the same frame flipped again";
	EXPECT_TRUE(is(order.Next(3), 3, true, false));
	EXPECT_EQ(order.Flip(5), 5u) << "frames 3 and 4 never got a flip";
	EXPECT_TRUE(is(order.Next(6), 5, true, true));
	EXPECT_EQ(order.Flip(4), 0u) << "never back";
	EXPECT_TRUE(is(order.Next(6), 6, true, false));
}

TEST(LatencyStats, Percentiles) {
	Latency::Stats stats;
	EXPECT_EQ(stats.Percentile(50), 0.0);
	for (int ms = 1; ms <= 100; ++ms) stats.AddPresent(ms);
	stats.AddPresent(1e6);
	EXPECT_EQ(stats.Percentile(50), 51.0);
	EXPECT_EQ(stats.Percentile(95), 96.0);
	EXPECT_EQ(stats.Percentile(100), 499.0);
}

TEST(FrameGeneration, ReadsTheCamera) {
	constexpr float NEAR_PLANE = 0.1f, FAR_PLANE = 5000.0f, TANGENT = 0.5f;
	const float     finite[4] {-NEAR_PLANE / (FAR_PLANE - NEAR_PLANE),
	                NEAR_PLANE * FAR_PLANE / (FAR_PLANE - NEAR_PLANE), 0.9f, TANGENT};
	auto            camera = FrameGeneration::ReadCamera(finite, 1.0f);
	ASSERT_TRUE(camera.has_value());
	EXPECT_NEAR(camera->near_plane, NEAR_PLANE, 1e-4f);
	EXPECT_NEAR(camera->far_plane, FAR_PLANE, 5.0f);
	EXPECT_NEAR(camera->vertical_fov, 0.9273f, 1e-3f);

	const float infinite[4] {-std::numeric_limits<float>::epsilon(), NEAR_PLANE, 0.9f, TANGENT};
	camera = FrameGeneration::ReadCamera(infinite, 0.0f);
	ASSERT_TRUE(camera.has_value());
	EXPECT_NEAR(camera->near_plane, NEAR_PLANE, 1e-4f);
	EXPECT_EQ(camera->far_plane, 0.0f);
	EXPECT_EQ(camera->meters, 1.0f);

	const float none[4] {};
	EXPECT_FALSE(FrameGeneration::ReadCamera(none, 1.0f).has_value());
}

TEST(FrameGeneration, IsOffByDefault) {
	Config::Initialize();
	Config::ConfigOptions options;
	EXPECT_FALSE(options.frame_generation);
	EXPECT_EQ(options.frame_generation_max, 20u);
	Config::Load(options);
	FrameGeneration::Load();
	EXPECT_FALSE(FrameGeneration::Enabled());
	Config::Shutdown();
}

VKAPI_ATTR vk::Bool32 VKAPI_CALL
CountError(vk::DebugUtilsMessageSeverityFlagBitsEXT, vk::DebugUtilsMessageTypeFlagsEXT,
           const vk::DebugUtilsMessengerCallbackDataEXT* data, void* user) {
	if (!FrameGeneration::IsKnownError(data->pMessageIdName, data->pMessage)) {
		std::printf("validation: %s\n", data->pMessage);
		++*static_cast<int*>(user);
	}
	return VK_FALSE;
}

struct TestImage {
	vk::Image        image;
	vk::DeviceMemory memory;
	vk::Format       format;
	uint32_t         width;
	uint32_t         height;

	[[nodiscard]] Dlss::Resource Describe(bool write) const {
		return {.image      = static_cast<VkImage>(image),
		        .format     = static_cast<VkFormat>(format),
		        .width      = width,
		        .height     = height,
		        .read_write = write};
	}
};

// A bright square moves to the right over a dark ground: between the pictures it must be half way.
// Runs at the sizes of Ghost of Yotei and prints what that costs. Needs the DLLs in fsr\.
TEST(FrameGeneration, InterpolatesOnTheGpuWithoutValidationErrors) {
	Config::Initialize();
	Config::ConfigOptions options;
	options.frame_generation = true;
	Config::Load(options);
	FrameGeneration::Load();
	auto* loader = SDL_LoadObject("vulkan-1.dll");
	if (!FrameGeneration::Enabled() || loader == nullptr) {
		FrameGeneration::Shutdown();
		Config::Shutdown();
		GTEST_SKIP() << "no FidelityFX DLLs or no Vulkan";
	}
	VULKAN_HPP_DEFAULT_DISPATCHER.init(reinterpret_cast<PFN_vkGetInstanceProcAddr>(
	    SDL_LoadFunction(loader, "vkGetInstanceProcAddr")));

	int                             errors = 0;
	const vk::ApplicationInfo       app {.apiVersion = VK_API_VERSION_1_3};
	const std::array                layers {"VK_LAYER_KHRONOS_validation"};
	const std::array                instance_extensions {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
	vk::InstanceCreateInfo          instance_info {.pApplicationInfo = &app};
	const auto available_layers = EnumerateVulkan<vk::LayerProperties>(
	    "layers", [](uint32_t* count, vk::LayerProperties* values) {
		    return vk::enumerateInstanceLayerProperties(count, values);
	    });
	const bool validation =
	    std::ranges::any_of(available_layers, [&](const vk::LayerProperties& layer) {
		    return std::string_view(layer.layerName.data()) == layers[0];
	    });
	if (validation) {
		instance_info.enabledLayerCount       = 1;
		instance_info.ppEnabledLayerNames     = layers.data();
		instance_info.enabledExtensionCount   = 1;
		instance_info.ppEnabledExtensionNames = instance_extensions.data();
	}
	vk::Instance instance;
	ASSERT_EQ(vk::createInstance(&instance_info, nullptr, &instance), vk::Result::eSuccess);
	VULKAN_HPP_DEFAULT_DISPATCHER.init(instance);
	vk::DebugUtilsMessengerEXT messenger;
	if (validation) {
		const vk::DebugUtilsMessengerCreateInfoEXT info {
		    .messageSeverity = vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
		    .messageType     = vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
		    .pfnUserCallback = CountError,
		    .pUserData       = &errors};
		ASSERT_EQ(instance.createDebugUtilsMessengerEXT(&info, nullptr, &messenger),
		          vk::Result::eSuccess);
	}

	const auto devices = EnumerateVulkan<vk::PhysicalDevice>(
	    "devices", [&](uint32_t* count, vk::PhysicalDevice* values) {
		    return instance.enumeratePhysicalDevices(count, values);
	    });
	ASSERT_FALSE(devices.empty());
	auto physical = devices[0];
	for (const auto candidate: devices) {
		if (candidate.getProperties().deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
			physical = candidate;
			break;
		}
	}
	const auto families = physical.getQueueFamilyProperties();
	uint32_t   family   = 0;
	while (family < families.size() &&
	       !(families[family].queueFlags & vk::QueueFlagBits::eGraphics)) {
		++family;
	}
	ASSERT_LT(family, families.size());

	// The features that vulkanWindow.cpp turns on for this library.
	vk::StructureChain<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan12Features,
	                   vk::PhysicalDeviceVulkan13Features,
	                   vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>
	    supported;
	const std::array device_extensions {VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME};
	const auto       available_extensions = EnumerateVulkan<vk::ExtensionProperties>(
	    "device extensions", [&](uint32_t* count, vk::ExtensionProperties* values) {
		    return physical.enumerateDeviceExtensionProperties(nullptr, count, values);
	    });
	const bool derivatives =
	    std::ranges::any_of(available_extensions, [&](const vk::ExtensionProperties& extension) {
		    return std::string_view(extension.extensionName.data()) == device_extensions[0];
	    });
	if (!derivatives) {
		supported.unlink<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>();
	}
	physical.getFeatures2(&supported.get<vk::PhysicalDeviceFeatures2>());
	const auto& core = supported.get<vk::PhysicalDeviceFeatures2>().features;
	const auto& in12 = supported.get<vk::PhysicalDeviceVulkan12Features>();
	const auto& in13 = supported.get<vk::PhysicalDeviceVulkan13Features>();
	const float priority = 1.0f;
	const vk::DeviceQueueCreateInfo queue_info {
	    .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
	vk::StructureChain<vk::DeviceCreateInfo, vk::PhysicalDeviceFeatures2,
	                   vk::PhysicalDeviceVulkan12Features, vk::PhysicalDeviceVulkan13Features,
	                   vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>
	    create;
	auto& device_info                = create.get<vk::DeviceCreateInfo>();
	device_info.queueCreateInfoCount = 1;
	device_info.pQueueCreateInfos    = &queue_info;
	std::vector<const char*> enabled_extensions {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME};
	if (derivatives) {
		enabled_extensions.push_back(device_extensions[0]);
	}
	device_info.enabledExtensionCount   = static_cast<uint32_t>(enabled_extensions.size());
	device_info.ppEnabledExtensionNames = enabled_extensions.data();
	if (derivatives) {
		auto& linear = create.get<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>();
		linear.computeDerivativeGroupLinear =
		    supported.get<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>()
		        .computeDerivativeGroupLinear;
	} else {
		create.unlink<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>();
	}
	auto& features                                = create.get<vk::PhysicalDeviceFeatures2>().features;
	features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
	features.shaderStorageImageReadWithoutFormat  = core.shaderStorageImageReadWithoutFormat;
	features.shaderInt16                          = core.shaderInt16;
	auto& features12                              = create.get<vk::PhysicalDeviceVulkan12Features>();
	features12.shaderFloat16                      = in12.shaderFloat16;
	features12.shaderInt8                         = in12.shaderInt8;
	features12.separateDepthStencilLayouts        = in12.separateDepthStencilLayouts;
	auto& features13                              = create.get<vk::PhysicalDeviceVulkan13Features>();
	features13.synchronization2                   = VK_TRUE;
	features13.subgroupSizeControl                = in13.subgroupSizeControl;
	features13.computeFullSubgroups               = in13.computeFullSubgroups;
	features13.shaderIntegerDotProduct            = in13.shaderIntegerDotProduct;
	vk::Device device;
	ASSERT_EQ(physical.createDevice(&create.get<vk::DeviceCreateInfo>(), nullptr, &device),
	          vk::Result::eSuccess);
	VULKAN_HPP_DEFAULT_DISPATCHER.init(device);
	vk::Queue queue;
	device.getQueue(family, 0, &queue);
	FrameGeneration::Init(physical, device, VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr);
	ASSERT_TRUE(FrameGeneration::Enabled());

	const auto memories = physical.getMemoryProperties();
	const auto allocate = [&](const vk::MemoryRequirements& needs, vk::MemoryPropertyFlags flags) {
		uint32_t type = 0;
		while (type < memories.memoryTypeCount &&
		       ((needs.memoryTypeBits >> type & 1u) == 0 ||
		        (memories.memoryTypes[type].propertyFlags & flags) != flags)) {
			++type;
		}
		const vk::MemoryAllocateInfo info {.allocationSize = needs.size, .memoryTypeIndex = type};
		vk::DeviceMemory             memory;
		EXPECT_EQ(device.allocateMemory(&info, nullptr, &memory), vk::Result::eSuccess);
		return memory;
	};
	const auto make_image = [&](vk::Format format, uint32_t width, uint32_t height, bool storage) {
		TestImage                 image {.format = format, .width = width, .height = height};
		const vk::ImageCreateInfo info {
		    .imageType   = vk::ImageType::e2D,
		    .format      = format,
		    .extent      = {width, height, 1},
		    .mipLevels   = 1,
		    .arrayLayers = 1,
		    .samples     = vk::SampleCountFlagBits::e1,
		    .tiling      = vk::ImageTiling::eOptimal,
		    .usage = vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst |
		             vk::ImageUsageFlagBits::eSampled |
		             (storage ? vk::ImageUsageFlagBits::eStorage : vk::ImageUsageFlags {})};
		EXPECT_EQ(device.createImage(&info, nullptr, &image.image), vk::Result::eSuccess);
		image.memory = allocate(device.getImageMemoryRequirements(image.image),
		                        vk::MemoryPropertyFlagBits::eDeviceLocal);
		EXPECT_EQ(device.bindImageMemory(image.image, image.memory, 0), vk::Result::eSuccess);
		return image;
	};

	constexpr uint32_t WIDTH = 2560, HEIGHT = 1440, RENDER_WIDTH = 1792, RENDER_HEIGHT = 1008;
	constexpr uint32_t SIDE = 240, TOP = 600, MOVE = 160;
	constexpr std::array<uint32_t, 2> LEFT {400, 400 + MOVE}; // Of the square in each picture.
	const std::array colors {
	    make_image(vk::Format::eA2B10G10R10UnormPack32, WIDTH, HEIGHT, false),
	    make_image(vk::Format::eA2B10G10R10UnormPack32, WIDTH, HEIGHT, false)};
	const std::array depths {
	    make_image(vk::Format::eR32Sfloat, RENDER_WIDTH, RENDER_HEIGHT, false),
	    make_image(vk::Format::eR32Sfloat, RENDER_WIDTH, RENDER_HEIGHT, false)};
	const std::array motions {
	    make_image(vk::Format::eR16G16Sfloat, RENDER_WIDTH, RENDER_HEIGHT, false),
	    make_image(vk::Format::eR16G16Sfloat, RENDER_WIDTH, RENDER_HEIGHT, false)};
	const auto output = make_image(vk::Format::eA2B10G10R10UnormPack32, WIDTH, HEIGHT, true);

	constexpr vk::DeviceSize   STAGING = vk::DeviceSize {WIDTH} * HEIGHT * 4;
	const vk::BufferCreateInfo buffer_info {.size  = STAGING,
	                                        .usage = vk::BufferUsageFlagBits::eTransferSrc |
	                                                 vk::BufferUsageFlagBits::eTransferDst};
	vk::Buffer                 staging;
	ASSERT_EQ(device.createBuffer(&buffer_info, nullptr, &staging), vk::Result::eSuccess);
	const auto staging_memory = allocate(device.getBufferMemoryRequirements(staging),
	                                     vk::MemoryPropertyFlagBits::eHostVisible |
	                                         vk::MemoryPropertyFlagBits::eHostCoherent);
	ASSERT_EQ(device.bindBufferMemory(staging, staging_memory, 0), vk::Result::eSuccess);
	void* mapped = nullptr;
	ASSERT_EQ(device.mapMemory(staging_memory, 0, STAGING, {}, &mapped), vk::Result::eSuccess);
	auto* pixels = static_cast<uint32_t*>(mapped);

	const vk::CommandPoolCreateInfo pool_info {.queueFamilyIndex = family};
	vk::CommandPool                 pool;
	ASSERT_EQ(device.createCommandPool(&pool_info, nullptr, &pool), vk::Result::eSuccess);
	const vk::QueryPoolCreateInfo query_info {.queryType  = vk::QueryType::eTimestamp,
	                                          .queryCount = 2};
	vk::QueryPool                 queries;
	ASSERT_EQ(device.createQueryPool(&query_info, nullptr, &queries), vk::Result::eSuccess);
	const auto run = [&](auto&& record) {
		const vk::CommandBufferAllocateInfo info {.commandPool        = pool,
		                                          .commandBufferCount = 1};
		vk::CommandBuffer                   command;
		EXPECT_EQ(device.allocateCommandBuffers(&info, &command), vk::Result::eSuccess);
		const vk::CommandBufferBeginInfo begin {
		    .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
		EXPECT_EQ(command.begin(&begin), vk::Result::eSuccess);
		record(command);
		const vk::MemoryBarrier2 barrier {.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
		                                  .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
		                                  .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
		                                  .dstAccessMask = vk::AccessFlagBits2::eMemoryRead |
		                                                   vk::AccessFlagBits2::eMemoryWrite};
		command.pipelineBarrier2(
		    vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
		EXPECT_EQ(command.end(), vk::Result::eSuccess);
		const vk::SubmitInfo submit {.commandBufferCount = 1, .pCommandBuffers = &command};
		EXPECT_EQ(queue.submit(1, &submit, nullptr), vk::Result::eSuccess);
		EXPECT_EQ(queue.waitIdle(), vk::Result::eSuccess);
		device.freeCommandBuffers(pool, 1, &command);
	};
	const auto to_general = [](vk::CommandBuffer command, const TestImage& image) {
		const vk::ImageMemoryBarrier2 barrier {
		    .srcStageMask        = vk::PipelineStageFlagBits2::eAllCommands,
		    .dstStageMask        = vk::PipelineStageFlagBits2::eAllCommands,
		    .dstAccessMask       = vk::AccessFlagBits2::eMemoryRead |
		                           vk::AccessFlagBits2::eMemoryWrite,
		    .oldLayout           = vk::ImageLayout::eUndefined,
		    .newLayout           = vk::ImageLayout::eGeneral,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .image               = image.image,
		    .subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
		command.pipelineBarrier2(
		    vk::DependencyInfo {.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier});
	};
	const auto region = [](const TestImage& image) {
		return vk::BufferImageCopy {
		    .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
		    .imageExtent      = {image.width, image.height, 1}};
	};
	// Fills an image with `ground` and the square of picture `index` with `square`.
	const auto fill = [&](const TestImage& image, size_t index, uint32_t ground, uint32_t square) {
		for (uint32_t y = 0; y < image.height; ++y) {
			for (uint32_t x = 0; x < image.width; ++x) {
				const uint32_t full_x = x * WIDTH / image.width;
				const uint32_t full_y = y * HEIGHT / image.height;
				const bool     inside = full_x >= LEFT[index] && full_x < LEFT[index] + SIDE &&
				                    full_y >= TOP && full_y < TOP + SIDE;
				pixels[y * image.width + x] = inside ? square : ground;
			}
		}
		run([&](vk::CommandBuffer command) {
			to_general(command, image);
			const auto copy = region(image);
			command.copyBufferToImage(staging, image.image, vk::ImageLayout::eGeneral, 1, &copy);
		});
	};
	for (size_t i = 0; i < 2; ++i) {
		fill(colors[i], i, 0xc0000000u | 100u | 100u << 10u | 100u << 20u, 0xffffffffu);
		fill(depths[i], i, 0x3c23d70au, 0x3f000000u); // 0.01 and, nearer, 0.5.
		// To where the pixel was before, in parts of the picture: -160 / 2560 as a half float.
		fill(motions[i], i, 0u, i == 0 ? 0u : 0xac00u);
	}
	run([&](vk::CommandBuffer command) { to_general(command, output); });

	auto* context = FrameGeneration::CreateContext(
	    {.width             = WIDTH,
	     .height            = HEIGHT,
	     .format            = VK_FORMAT_A2B10G10R10_UNORM_PACK32,
	     .max_render_width  = RENDER_WIDTH,
	     .max_render_height = RENDER_HEIGHT});
	ASSERT_NE(context, nullptr);
	const auto picture = [&](uint64_t id, size_t index, bool reset,
	                         const TestImage* hudless = nullptr) {
		const FrameGeneration::Inputs inputs {
		    .width        = RENDER_WIDTH,
		    .height       = RENDER_HEIGHT,
		    .motion_scale = {static_cast<float>(RENDER_WIDTH), static_cast<float>(RENDER_HEIGHT)},
		    .camera = {.near_plane = 0.1f, .far_plane = 1000.0f, .vertical_fov = 1.0f, .meters = 1.0f},
		    .cut    = reset};
		run([&](vk::CommandBuffer command) {
			command.resetQueryPool(queries, 0, 2);
			command.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, queries, 0);
			EXPECT_TRUE(FrameGeneration::Prepare(command, context, id, inputs,
			                                     depths[index].Describe(false),
			                                     motions[index].Describe(false), 33.0f));
			if (hudless != nullptr) {
				EXPECT_TRUE(FrameGeneration::SetHudless(context, id, hudless->Describe(false)));
			}
			EXPECT_TRUE(FrameGeneration::Interpolate(command, context, id,
			                                         colors[index].Describe(false),
			                                         output.Describe(true), false, reset));
			command.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, queries, 1);
		});
		std::array<uint64_t, 2> times {};
		EXPECT_EQ(device.getQueryPoolResults(queries, 0, 2, sizeof(times), times.data(),
		                                     sizeof(uint64_t), vk::QueryResultFlagBits::e64),
		          vk::Result::eSuccess);
		return static_cast<double>(times[1] - times[0]) *
		       physical.getProperties().limits.timestampPeriod / 1e6;
	};
	(void)picture(1, 0, true);
	(void)picture(2, 1, false);
	run([&](vk::CommandBuffer command) {
		const auto copy = region(output);
		command.copyImageToBuffer(output.image, vk::ImageLayout::eGeneral, staging, 1, &copy);
	});
	const auto bright = [&](uint32_t x) {
		return (pixels[(TOP + SIDE / 2) * WIDTH + x] & 0x3ffu) > 600u;
	};
	constexpr uint32_t MIDDLE = (LEFT[0] + LEFT[1]) / 2;
	EXPECT_TRUE(bright(MIDDLE + 20)) << "left edge, only in the first picture";
	EXPECT_TRUE(bright(MIDDLE + SIDE - 20)) << "right edge, only in the second picture";
	EXPECT_FALSE(bright(MIDDLE - 40)) << "where the square has left";
	EXPECT_FALSE(bright(MIDDLE + SIDE + 40)) << "where the square has not arrived";

	// A panned scene behind a sign that stands still, as a game's UI does. Tells how far the generated
	// picture is from the right one in both, for motion vectors that are zero, right or not a number, and
	// for right ones with the picture from before the sign, which HudlessPass takes through the last pass.
	// A layer that hides 30 % of all of it must not count as such a sign.
	constexpr uint32_t PAN = 32, SIGN_LEFT = 1000, SIGN_TOP = 300, SIGN_SIDE = 256;
	const auto         scene = [](uint32_t x, uint32_t y) {
		const uint32_t cell = ((x / 24u) * 2654435761u) ^ ((y / 24u) * 2246822519u);
		return 200u + ((cell >> 13u) & 0x1ffu);
	};
	const auto on_sign = [](uint32_t x, uint32_t y) {
		return x - SIGN_LEFT < SIGN_SIDE && y - SIGN_TOP < SIGN_SIDE;
	};
	const auto look = [&](uint32_t x, uint32_t y, uint32_t shift) {
		if (on_sign(x, y)) return ((x / 8u ^ y / 16u) & 1u) != 0 ? 1000u : 40u;
		return scene(x + shift, y);
	};
	// What the game's last pass makes of the picture, whose noise is added below.
	std::array<uint32_t, 1024> last_pass {};
	for (uint32_t i = 0; i < last_pass.size(); ++i) {
		const double x      = i / 1023.0;
		const double linear = x * ((5.8733921 * x + 0.2533932) * x + 0.0784173) /
		                      (((0.1470415 * x - 1.2869875) * x + 6.3594828) * x + 1.0);
		const double shown  = linear <= 0.0031308 ? 12.92 * linear
		                                          : 1.055 * std::pow(linear, 1.0 / 2.4) - 0.055;
		last_pass[i]        = static_cast<uint32_t>(std::lround(std::clamp(shown, 0.0, 1.0) * 1023.0));
	}
	HudlessPass pass;
	pass.Create(device);
	const auto hudless = make_image(vk::Format::eA2B10G10R10UnormPack32, WIDTH, HEIGHT, true);
	const vk::BufferCreateInfo count_info {.size  = sizeof(uint32_t),
	                                       .usage = vk::BufferUsageFlagBits::eStorageBuffer |
	                                                vk::BufferUsageFlagBits::eTransferSrc |
	                                                vk::BufferUsageFlagBits::eTransferDst};
	vk::Buffer                 count_buffer;
	ASSERT_EQ(device.createBuffer(&count_info, nullptr, &count_buffer), vk::Result::eSuccess);
	const auto count_memory = allocate(device.getBufferMemoryRequirements(count_buffer),
	                                   vk::MemoryPropertyFlagBits::eDeviceLocal);
	ASSERT_EQ(device.bindBufferMemory(count_buffer, count_memory, 0), vk::Result::eSuccess);
	const auto make_view = [&](const TestImage& image) {
		const vk::ImageViewCreateInfo info {
		    .image            = image.image,
		    .viewType         = vk::ImageViewType::e2D,
		    .format           = image.format,
		    .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
		vk::ImageView view;
		EXPECT_EQ(device.createImageView(&info, nullptr, &view), vk::Result::eSuccess);
		return view;
	};
	const std::array views {make_view(colors[0]), make_view(colors[1]), make_view(hudless)};

	struct Case {
		const char* kind;
		uint32_t    vector;
		bool        hudless;
		uint32_t    left        = 10; // Tenths of the scene under a black layer.
		float       least_scene = 2.0f;
	};
	double   sign_moved = 0.0, scene_moved = 0.0; // With right motion vectors, without the picture.
	double   scene_doubled = 0.0;                 // Under a layer that counts as UI.
	uint64_t next_id = 3;
	for (const auto& [kind, vector, with_hudless, left, least_scene]:
	     {Case {"zero", 0u, false}, Case {"right", 0x2200u, false}, Case {"NaN", 0x7e007e00u, false},
	      Case {"right, without the sign", 0x2200u, true},
	      Case {"right, a layer as UI", 0x2200u, true, 7},
	      Case {"right, a layer as scene", 0x2200u, true, 7, 0.5f}}) {
		const auto layered = [&](uint32_t x, uint32_t y, uint32_t shift) {
			return on_sign(x, y) ? look(x, y, shift) : look(x, y, shift) * left / 10u;
		};
		for (uint32_t i = 0; i < 4; ++i) {
			const auto& color = colors[i % 2];
			for (uint32_t y = 0; y < HEIGHT; ++y) {
				for (uint32_t x = 0; x < WIDTH; ++x) {
					const uint32_t noise  = (x * 7u + y * 13u) % 3u; // One step up or down.
					const uint32_t shown  = last_pass[layered(x, y, i * PAN)] + noise - 1u;
					pixels[y * WIDTH + x] = 0xc0000000u | shown * 0x100401u;
				}
			}
			run([&](vk::CommandBuffer command) {
				to_general(command, color);
				const auto copy = region(color);
				command.copyBufferToImage(staging, color.image, vk::ImageLayout::eGeneral, 1, &copy);
			});
			if (with_hudless) {
				for (uint32_t y = 0; y < HEIGHT; ++y) {
					for (uint32_t x = 0; x < WIDTH; ++x) {
						pixels[y * WIDTH + x] = 0xc0000000u | scene(x + i * PAN, y) * 0x100401u;
					}
				}
				run([&](vk::CommandBuffer command) {
					to_general(command, hudless);
					const auto copy = region(hudless);
					command.copyBufferToImage(staging, hudless.image, vk::ImageLayout::eGeneral, 1,
					                          &copy);
				});
				run([&](vk::CommandBuffer command) {
					pass.Record(command, views[i % 2], views[2], count_buffer,
					            {.curve     = {12.92f, 1.0f / 2.4f, 1.055f, -0.055f},
					             .size      = {WIDTH, HEIGHT},
					             .tolerance = 2.5f / 1023.0f,
					             .least_scene = least_scene});
				});
				run([&](vk::CommandBuffer command) {
					const vk::BufferCopy copy {0, 0, sizeof(uint32_t)};
					command.copyBuffer(count_buffer, staging, 1, &copy);
				});
				if (left == 10) {
					EXPECT_EQ(pixels[0], SIGN_SIDE * SIGN_SIDE) << "only the sign differs";
				} else if (least_scene <= 1.0f) {
					// Two rows of groups are half sign and half scene.
					EXPECT_EQ(pixels[0], SIGN_SIDE * (SIGN_SIDE + 8)) << "the layer is part of the scene";
				} else {
					EXPECT_GT(pixels[0], WIDTH * HEIGHT / 10 * 9) << "the layer differs";
				}
			}
			fill(depths[i % 2], 0, 0x3c23d70au, 0x3c23d70au);
			fill(motions[i % 2], 0, vector, vector);
			(void)picture(next_id++, i % 2, i == 0, with_hudless ? &hudless : nullptr);
		}
		run([&](vk::CommandBuffer command) {
			const auto copy = region(output);
			command.copyImageToBuffer(output.image, vk::ImageLayout::eGeneral, staging, 1, &copy);
		});
		double   errors_in[2] {};
		uint64_t count[2] {};
		for (uint32_t y = 200; y < 700; ++y) {
			for (uint32_t x = 700; x < 1600; ++x) {
				const auto is   = static_cast<int>(pixels[y * WIDTH + x] & 0x3ffu);
				const auto part = on_sign(x, y) ? 1 : 0;
				errors_in[part] +=
				    std::abs(is - static_cast<int>(last_pass[layered(x, y, 3 * PAN - PAN / 2)]));
				count[part]++;
			}
		}
		const double scene_error = errors_in[0] / static_cast<double>(count[0]);
		const double sign_error  = errors_in[1] / static_cast<double>(count[1]);
		std::printf("motion %s: mean error of 1023 in the scene %.1f, on the sign %.1f\n", kind,
		            scene_error, sign_error);
		if (left != 10 && least_scene > 1.0f) {
			scene_doubled = scene_error;
			EXPECT_GT(scene_doubled, 2.0 * scene_moved) << "the scene under the layer is that of the newer frame";
		} else if (left != 10) {
			EXPECT_LE(sign_error, 4.0) << "the sign stands still";
			EXPECT_LE(scene_error, scene_moved + 4.0) << "the scene moves under the layer";
			EXPECT_LT(scene_error, scene_doubled / 2.0);
		} else if (with_hudless) {
			// The sign is that of the finished picture, noise included: at most one step off, and one of
			// 8 bits is allowed.
			EXPECT_LE(sign_error, 4.0) << "the sign stands still";
			EXPECT_LE(scene_error, scene_moved + 4.0) << "the scene moves as without the picture";
			EXPECT_GT(sign_moved, 4.0) << "without the picture the sign is dragged along";
		} else if (vector == 0x2200u) {
			sign_moved  = sign_error;
			scene_moved = scene_error;
		}
	}

	std::vector<double> costs;
	for (uint64_t id = next_id; id < next_id + 20; ++id) {
		costs.push_back(picture(id, id % 2, false));
	}
	std::ranges::sort(costs);
	std::printf("frame generation %ux%u from %ux%u on %s: median %.2f ms, longest %.2f ms, %llu MB\n",
	            WIDTH, HEIGHT, RENDER_WIDTH, RENDER_HEIGHT,
	            physical.getProperties().deviceName.data(), costs[costs.size() / 2], costs.back(),
	            static_cast<unsigned long long>(FrameGeneration::MemoryUsage(context) >> 20u));
	if (!validation) {
		std::printf("WARNING: no validation layer, so nothing was validated\n");
	}
	FrameGeneration::ReleaseContext(context);
	EXPECT_EQ(errors, 0);

	pass.Destroy(device);
	for (const auto view: views) {
		device.destroyImageView(view, nullptr);
	}
	device.destroyImage(hudless.image, nullptr);
	device.freeMemory(hudless.memory, nullptr);
	device.destroyBuffer(count_buffer, nullptr);
	device.freeMemory(count_memory, nullptr);

	for (const auto& images: {colors, depths, motions}) {
		for (const auto& image: images) {
			device.destroyImage(image.image, nullptr);
			device.freeMemory(image.memory, nullptr);
		}
	}
	device.destroyImage(output.image, nullptr);
	device.freeMemory(output.memory, nullptr);
	device.destroyBuffer(staging, nullptr);
	device.freeMemory(staging_memory, nullptr);
	device.destroyQueryPool(queries, nullptr);
	device.destroyCommandPool(pool, nullptr);
	FrameGeneration::Shutdown();
	device.destroy(nullptr);
	if (messenger) {
		instance.destroyDebugUtilsMessengerEXT(messenger, nullptr);
	}
	instance.destroy(nullptr);
	Config::Shutdown();
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
