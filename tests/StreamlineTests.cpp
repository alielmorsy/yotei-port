#include "common/emulatorConfig.h"
#include "common/frameLatency.h"
#include "graphics/guest_gpu/pssr.h"
#include "graphics/host_gpu/renderer/upscaler/streamline.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>

// The shader-compile HUD, which creating a feature reports to, is not part of these tests.
namespace Libs::Graphics {
void BeginLiveShaderCompile(uint64_t, bool) noexcept {}
void EndLiveShaderCompile(uint32_t, bool) noexcept {}
} // namespace Libs::Graphics

namespace {

using namespace Libs::Graphics;
using namespace Libs::Graphics::Streamline;

// Stands in for Streamline and writes down what it is told.
struct Library {
	struct Tagged {
		uint32_t  token;
		uint32_t  buffer;
		Lifecycle lifecycle;
		Extent    extent;
		void*     image;
	};
	std::vector<std::pair<uint32_t, Constants>> constants; // By token.
	std::vector<Tagged>                         tags;
	std::vector<uint32_t>                       evaluated;
	std::vector<std::pair<Marker, uint32_t>>    markers;
	std::vector<DlssgOptions>                   generation;
	std::vector<uint32_t>                       slept;
	uint32_t                                    reflex_mode = 0;
	DlssOptions                                 upscaling;
	uint32_t                                    most       = 1;
	uint32_t                                    presented  = 1;
	uint32_t                                    status     = 0;
	int                                         evaluation = OK;
	int                                         tagging    = OK;
	int                                         generating = OK; // Of the options and the state.
};
Library                 g_library;
std::map<uint32_t, uint32_t> g_tokens;

uint32_t Index(const FrameToken& token) {
	return reinterpret_cast<const uint32_t&>(token);
}

Functions Fake() {
	Functions api {};
	api.shutdown            = [] { return OK; };
	api.get_new_frame_token = [](FrameToken*& token, const uint32_t* index) {
		g_tokens[*index] = *index;
		token            = reinterpret_cast<FrameToken*>(&g_tokens[*index]);
		return OK;
	};
	api.set_constants = [](const Constants& constants, const FrameToken& token, const Viewport&) {
		g_library.constants.emplace_back(Index(token), constants);
		return OK;
	};
	api.set_tags = [](const FrameToken& token, const Viewport&, const ResourceTag* tags, uint32_t count, void*) {
		for (uint32_t i = 0; i < count; ++i) {
			g_library.tags.push_back(
			    {Index(token), tags[i].buffer, tags[i].lifecycle, tags[i].extent, tags[i].resource->image});
		}
		return g_library.tagging;
	};
	api.evaluate_feature = [](uint32_t feature, const FrameToken& token, const Base* const* inputs, uint32_t count,
	                          void*) {
		EXPECT_EQ(feature, DLSS);
		g_library.evaluated.push_back(Index(token));
		for (uint32_t i = 1; i < count; ++i) {
			const auto& tag = *reinterpret_cast<const ResourceTag*>(inputs[i]);
			g_library.tags.push_back({Index(token), tag.buffer, tag.lifecycle, tag.extent, tag.resource->image});
		}
		return g_library.evaluation;
	};
	api.dlssg_set_options = [](const Viewport&, const DlssgOptions& options) {
		g_library.generation.push_back(options);
		return g_library.generating;
	};
	api.dlssg_get_state = [](const Viewport&, DlssgState& state, const DlssgOptions*) {
		state.most_to_generate = g_library.most;
		state.presented        = g_library.presented;
		state.status           = g_library.status;
		return g_library.generating;
	};
	api.pcl_set_marker = [](Marker marker, const FrameToken& token) {
		g_library.markers.emplace_back(marker, Index(token));
		return OK;
	};
	api.reflex_set_options = [](const ReflexOptions& options) {
		g_library.reflex_mode = options.mode;
		return OK;
	};
	api.reflex_sleep = [](const FrameToken& token) {
		g_library.slept.push_back(Index(token));
		return OK;
	};
	api.dlss_get_optimal_settings = [](const DlssOptions& options, DlssOptimalSettings& settings) {
		if (options.mode == 5 || options.output_width != 3840) {
			return 1; // The model has no ultra quality.
		}
		constexpr uint32_t OPTIMAL[] {0, 1920, 2227, 2560, 1280, 0, 3840};
		settings.width               = OPTIMAL[options.mode];
		settings.height              = settings.width * 9 / 16;
		return OK;
	};
	api.dlss_set_options = [](const Viewport&, const DlssOptions& options) {
		g_library.upscaling = options;
		return OK;
	};
	return api;
}

class StreamlineTest: public testing::Test {
protected:
	void SetUp() override {
		Config::Initialize();
		Start(2);
	}
	void TearDown() override {
		Shutdown();
		Config::Shutdown();
	}
	static void Start(uint32_t multiplier, uint32_t preset = 0) {
		Config::ConfigOptions config;
		config.frame_generation_multiplier = multiplier;
		config.dlss_preset                 = preset;
		Config::Load(config);
		g_library = {};
		Use(Fake(), true);
	}
};

// What Ghost of Yotei gives its FSR3 for a 2560x1440 picture from 1707x960.
FrameGeneration::Inputs SceneOf(float far_plane) {
	FrameGeneration::Inputs inputs {.width = 1707, .height = 960, .jitter = {0.25f, -0.125f},
	                                .motion_scale = {1707.0f, -960.0f}, .cut = false};
	const float near_plane = 0.1f;
	const float offset     = far_plane > 0.0f ? -near_plane / (far_plane - near_plane) : 0.0f;
	const float constants[4] {offset, near_plane * (1.0f - offset), 0.0f, std::tan(0.5f)};
	inputs.camera = *FrameGeneration::ReadCamera(constants, 1.0f);
	return inputs;
}

std::array<float, 4> Transform(const std::array<float, 4>& point, const Matrix& matrix) {
	std::array<float, 4> result {};
	for (int column = 0; column < 4; ++column) {
		for (int row = 0; row < 4; ++row) {
			result[column] += point[row] * matrix.m[row][column];
		}
	}
	return result;
}

TEST_F(StreamlineTest, ConstantsComeFromTheGame) {
	for (const float far_plane: {0.0f, 5000.0f}) {
		const auto constants = MakeConstants(SceneOf(far_plane));
		EXPECT_NEAR(constants.vertical_fov, 1.0f, 1e-5f);
		EXPECT_NEAR(constants.near_plane, 0.1f, 1e-5f);
		if (far_plane > 0.0f) {
			EXPECT_NEAR(constants.far_plane, far_plane, 5.0f);
		} else {
			EXPECT_GT(constants.far_plane, 1e5f);
			EXPECT_LT(constants.far_plane, 3e38f) << "Streamline's mark for a value left out";
		}
		EXPECT_FLOAT_EQ(constants.aspect_ratio, 1707.0f / 960.0f);
		EXPECT_FLOAT_EQ(constants.jitter[0], 0.25f);
		EXPECT_FLOAT_EQ(constants.motion_scale[0], 1.0f);
		EXPECT_FLOAT_EQ(constants.motion_scale[1], -1.0f);
		EXPECT_EQ(constants.depth_inverted, Boolean::True);
		EXPECT_EQ(constants.camera_motion_included, Boolean::True);
		EXPECT_EQ(constants.reset, Boolean::False);

		// A point at the upper edge of the picture, and back.
		const std::array<float, 4> point {1.0f, 20.0f * std::tan(0.5f), 20.0f, 1.0f};
		const auto                 clip = Transform(point, constants.view_to_clip);
		EXPECT_NEAR(clip[1] / clip[3], 1.0f, 1e-5f);
		EXPECT_FLOAT_EQ(clip[3], 20.0f);
		const auto back = Transform(clip, constants.clip_to_view);
		for (int i = 0; i < 4; ++i) {
			EXPECT_NEAR(back[i] / back[3], point[i], 2e-3f) << i;
		}
		const auto closest = Transform({0, 0, 0.1f, 1}, constants.view_to_clip);
		EXPECT_NEAR(closest[2] / closest[3], 1.0f, 1e-5f);
		if (far_plane > 0.0f) {
			const auto farthest = Transform({0, 0, far_plane, 1}, constants.view_to_clip);
			EXPECT_NEAR(farthest[2] / farthest[3], 0.0f, 1e-5f);
		}
	}
	auto cut = SceneOf(0.0f);
	cut.cut  = true;
	EXPECT_EQ(MakeConstants(cut).reset, Boolean::True);
}

Pssr::Request Request() {
	Pssr::Request request {};
	request.width        = 1920;
	request.height       = 1080;
	request.x            = 8;
	request.y            = 4;
	request.pre_exposure = 1.5f;
	request.flags        = Pssr::kReverseDepth | Pssr::kAutoExposure;
	return request;
}

Dlss::Inputs Images() {
	const auto image = [](uintptr_t name, uint32_t width) {
		return Dlss::Resource {.image  = reinterpret_cast<VkImage>(name),
		                       .format = VK_FORMAT_R16G16B16A16_SFLOAT,
		                       .width  = width,
		                       .height = width * 9 / 16};
	};
	return {image(1, 2560), image(2, 2560), image(3, 2560), nullptr, image(4, 3840)};
}

TEST_F(StreamlineTest, OneTokenGoesThroughTheWholeFrame) {
	auto first = Begin(SceneOf(0.0f));
	ASSERT_NE(first.token, nullptr);
	const auto images = Images();
	EXPECT_TRUE(Tag(nullptr, first, DEPTH, images.depth, 1707, 960));
	const auto creation = Choose(Request(), images);
	ASSERT_TRUE(creation);
	EXPECT_EQ(creation->mode, 0);
	EXPECT_TRUE(Upscale(nullptr, first, *creation, Request(), images));
	first.whole = true;

	// The next frame is begun before the first is presented, and is presented after it.
	auto second  = Begin(SceneOf(0.0f));
	second.whole = true;
	ASSERT_NE(second.token, first.token);
	BeforePresent(first);
	(void)AfterPresent(first);
	BeforePresent({}); // The first one again.
	(void)AfterPresent({});
	BeforePresent(second);
	(void)AfterPresent(second);

	const std::vector<std::pair<Marker, uint32_t>> markers {
	    {Marker::PresentStart, 1}, {Marker::PresentEnd, 1}, {Marker::PresentStart, 2}, {Marker::PresentEnd, 2}};
	EXPECT_EQ(g_library.markers, markers);
	ASSERT_EQ(g_library.constants.size(), 2u);
	EXPECT_EQ(g_library.constants[0].first, 1u);
	EXPECT_EQ(g_library.constants[1].first, 2u);
	EXPECT_EQ(g_library.evaluated, std::vector<uint32_t> {1});
	ASSERT_EQ(g_library.tags.size(), 5u);
	for (const auto& tag: g_library.tags) {
		EXPECT_EQ(tag.token, 1u);
	}
	EXPECT_EQ(g_library.tags[0].lifecycle, Lifecycle::OnlyValidNow) << "the game writes to it before the present";
	EXPECT_EQ(g_library.tags[0].extent.width, 1707u);
	EXPECT_EQ(g_library.tags[1].buffer, SCALING_INPUT);
	EXPECT_EQ(g_library.tags[1].extent.left, 8u);
	EXPECT_EQ(g_library.tags[1].extent.top, 4u);
	EXPECT_EQ(g_library.tags[1].extent.width, 1920u);
	EXPECT_EQ(g_library.tags[4].buffer, SCALING_OUTPUT);
	EXPECT_EQ(g_library.tags[4].extent.width, 3840u);

	// On, off for the picture shown again, on.
	ASSERT_EQ(g_library.generation.size(), 3u);
	EXPECT_EQ(g_library.generation[0].mode, 1u);
	EXPECT_EQ(g_library.generation[1].mode, 0u);
	EXPECT_EQ(g_library.generation[1].flags, DlssgOptions::RETAIN_RESOURCES_WHEN_OFF);
	EXPECT_EQ(g_library.generation[2].mode, 1u);
}

TEST_F(StreamlineTest, ReflexGivesAFrameItsTokenAtItsStart) {
	const auto early = Begin(SceneOf(0.0f)); // Before the first controller read.
	EXPECT_EQ(Index(*early.token), 1u);
	SetReflex(true);
	EXPECT_EQ(g_library.reflex_mode, 2u);

	BeginFrame(1, true);
	Note(Marker::SimulationStart, 1);
	BeginFrame(2, false); // The game is ahead of the lists.
	Note(Marker::SimulationStart, 2);
	Common::FrameLatency::BeginList(1);
	auto first = Begin(SceneOf(0.0f));
	Note(Marker::RenderSubmitEnd, 1);
	BeforePresent(first);
	(void)AfterPresent(first);
	Common::FrameLatency::BeginList(0);

	const auto one = Index(*TokenOf(1));
	const auto two = Index(*TokenOf(2));
	EXPECT_GT(one, 1u);
	EXPECT_EQ(two, one + 1);
	EXPECT_EQ(Index(*first.token), one);
	EXPECT_EQ(g_library.constants.back().first, one);
	EXPECT_EQ(g_library.slept, std::vector<uint32_t> {one}) << "only where the game may wait";
	const std::vector<std::pair<Marker, uint32_t>> markers {
	    {Marker::SimulationStart, one}, {Marker::SimulationStart, two}, {Marker::RenderSubmitEnd, one},
	    {Marker::PresentStart, one},    {Marker::PresentEnd, one}};
	EXPECT_EQ(g_library.markers, markers);

	for (uint64_t frame = 3; frame <= 5; ++frame) BeginFrame(frame, true);
	EXPECT_EQ(TokenOf(1), nullptr) << "long over";
	EXPECT_EQ(TokenOf(0), nullptr);
}

TEST_F(StreamlineTest, AFailedEvaluationIsToldToTheCaller) {
	const auto images = Images();
	const auto frame  = Begin(SceneOf(0.0f));
	const auto mode   = Choose(Request(), images);
	ASSERT_TRUE(mode);
	EXPECT_FALSE(Upscale(nullptr, {}, *mode, Request(), images)) << "no frame was begun";
	g_library.evaluation = 15;
	EXPECT_FALSE(Upscale(nullptr, frame, *mode, Request(), images));
	g_library.tagging = 15;
	EXPECT_FALSE(Tag(nullptr, frame, DEPTH, images.depth, 1, 1));
}

TEST_F(StreamlineTest, FullVideoMemoryStopsNothing) {
	const auto images    = Images();
	g_library.evaluation = OUT_OF_VIDEO_MEMORY;
	g_library.generating = OUT_OF_VIDEO_MEMORY;
	g_library.presented  = 2;
	for (const bool whole: {true, false, true}) { // The one between is a menu.
		auto frame  = Begin(SceneOf(0.0f));
		frame.whole = whole;
		EXPECT_TRUE(Upscale(nullptr, frame, *Choose(Request(), images), Request(), images));
		BeforePresent(frame);
		EXPECT_EQ(AfterPresent(frame), whole ? 1u : 0u);
	}
	ASSERT_EQ(g_library.generation.size(), 3u);
	EXPECT_EQ(g_library.generation.back().mode, 1u);
}

TEST_F(StreamlineTest, RefusedOptionsStopTheGeneration) {
	g_library.generating = 15;
	for (int i = 0; i < 2; ++i) {
		auto frame  = Begin(SceneOf(0.0f));
		frame.whole = true;
		BeforePresent(frame);
		(void)AfterPresent(frame);
	}
	EXPECT_EQ(g_library.generation.size(), 1u) << "asked again";
	EXPECT_FALSE(Generating());
}

TEST_F(StreamlineTest, DlssKeepsThePlayersPreset) {
	const auto images = Images();
	for (const uint32_t preset: {0u, 11u}) {
		Start(2, preset);
		EXPECT_TRUE(Upscale(nullptr, Begin(SceneOf(0.0f)), *Choose(Request(), images), Request(), images));
		for (const auto value: g_library.upscaling.presets) {
			EXPECT_EQ(value, preset);
		}
		EXPECT_EQ(g_library.upscaling.mode, 1u) << "performance; 0 is off";
		EXPECT_EQ(g_library.upscaling.output_width, 3840u);
		EXPECT_FLOAT_EQ(g_library.upscaling.pre_exposure, 1.5f);
		EXPECT_EQ(g_library.upscaling.auto_exposure, Boolean::True);
	}
	auto odd  = Request();
	odd.width = 1000;
	EXPECT_FALSE(Choose(odd, images)) << "no mode renders at that size";
}

TEST_F(StreamlineTest, TheCardLimitsTheMultiplier) {
	for (const auto [wanted, most, made]: {std::array {4u, 1u, 1u}, {4u, 5u, 3u}, {2u, 5u, 1u}, {3u, 0u, 1u}}) {
		Start(wanted);
		g_library.most = most;
		auto frame     = Begin(SceneOf(0.0f));
		frame.whole    = true;
		BeforePresent(frame);
		ASSERT_EQ(g_library.generation.size(), 1u);
		EXPECT_EQ(g_library.generation[0].frames_to_generate, made) << wanted << "x, " << most;
	}
}

TEST_F(StreamlineTest, CountsOnlyGeneratedFrames) {
	auto frame  = Begin(SceneOf(0.0f));
	frame.whole = true;
	BeforePresent(frame);
	g_library.presented = 2;
	EXPECT_EQ(AfterPresent(frame), 1u);
	EXPECT_TRUE(Generating());
	g_library.presented = 1; // The library dropped one.
	EXPECT_EQ(AfterPresent(frame), 0u);
	BeforePresent({}); // A menu.
	g_library.presented = 2;
	EXPECT_EQ(AfterPresent({}), 0u);
	EXPECT_FALSE(Generating());
}

TEST_F(StreamlineTest, StopsForGoodWhenItKeepsFailing) {
	const auto present = [](uint32_t status) {
		auto frame       = Begin(SceneOf(0.0f));
		frame.whole      = true;
		g_library.status = status;
		BeforePresent(frame);
		(void)AfterPresent(frame);
	};
	for (int i = 0; i < 20; ++i) present(2);
	present(0);
	for (int i = 0; i < 20; ++i) present(2);
	EXPECT_EQ(g_library.generation.size(), 1u) << "it may recover";
	for (int i = 0; i < 11; ++i) present(2);
	ASSERT_EQ(g_library.generation.size(), 2u);
	EXPECT_EQ(g_library.generation.back().mode, 0u);
	present(0);
	EXPECT_EQ(g_library.generation.size(), 2u);
}

TEST_F(StreamlineTest, NamesTheMissingFile) {
	const auto root = std::filesystem::temp_directory_path() / "kyty_streamline_tests";
	std::filesystem::remove_all(root);
	std::filesystem::create_directories(root / "dlss");
	const auto missing = [&](bool upscales) { return MissingFile(root, root / "dlss", upscales); };
	for (const char* name: {"sl.interposer.dll", "sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll",
	                        "nvngx_dlssg.dll"}) {
		EXPECT_TRUE(missing(false).starts_with(name)) << missing(false);
		std::ofstream(root / name) << "x";
	}
	EXPECT_EQ(missing(false), "");
	EXPECT_TRUE(missing(true).starts_with("sl.dlss.dll"));
	std::ofstream(root / "sl.dlss.dll") << "x";
	EXPECT_TRUE(missing(true).starts_with("nvngx_dlss.dll"));
	std::ofstream(root / "dlss/nvngx_dlss.dll") << "x";
	EXPECT_EQ(missing(true), "") << "the player's own DLSS file is enough";
	std::filesystem::remove_all(root);
}

TEST_F(StreamlineTest, SaysWhyItCannotRun) {
	EXPECT_NE(Describe(ADAPTER_NOT_SUPPORTED).find("RTX 40 or 50"), std::string::npos);
	EXPECT_NE(Describe(GPU_SCHEDULING_OFF).find("scheduling"), std::string::npos);
	EXPECT_NE(Describe(DRIVER_TOO_OLD).find("driver"), std::string::npos);
	EXPECT_NE(Describe(26).find("26"), std::string::npos);
}

TEST(StreamlineOff, NothingIsLoadedUnlessChosen) {
	Config::Initialize();
	for (const bool generation: {false, true}) {
		Config::ConfigOptions config;
		config.frame_generation = generation;
		Config::Load(config);
		Load();
		EXPECT_FALSE(Loaded());
		EXPECT_FALSE(Enabled());
		EXPECT_FALSE(Upscales());
		EXPECT_FALSE(Generating());
		EXPECT_FALSE(Attach(nullptr, nullptr));
	}
	Config::Shutdown();
}

// Without the files the program goes on as if it had not been chosen. SDL has loaded nothing.
TEST(StreamlineOff, FallsBackWithoutTheFiles) {
	Config::Initialize();
	Config::ConfigOptions config;
	config.frame_generation        = true;
	config.frame_generation_method = Config::FrameGenerationMethod::DLSS;
	config.streamline_folder       = std::filesystem::temp_directory_path() / "kyty_no_streamline";
	Config::Load(config);
	testing::internal::CaptureStdout();
	Load();
	const auto text = testing::internal::GetCapturedStdout();
	EXPECT_NE(text.find("sl.interposer.dll is missing"), std::string::npos) << text;
	EXPECT_NE(text.find("AMD's is used"), std::string::npos) << text;
	EXPECT_FALSE(Loaded());

	// Anything that only has the right names is not started.
	std::filesystem::create_directories(config.streamline_folder);
	for (const char* name: {"sl.interposer.dll", "sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll",
	                        "nvngx_dlssg.dll"}) {
		std::ofstream(config.streamline_folder / name) << "x";
	}
	testing::internal::CaptureStdout();
	EXPECT_EQ(Check(), 1);
	EXPECT_NE(testing::internal::GetCapturedStdout().find("no valid signature"), std::string::npos);
	std::filesystem::remove_all(config.streamline_folder);
	Config::Shutdown();
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
