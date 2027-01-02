// Runs the emulator's own command line code, with the game start replaced.
#define wmain KytyMain
#define main KytyMain
#include "main.cpp"
#undef main
#undef wmain

#include <fstream>
#include <gtest/gtest.h>
#include <optional>

#ifdef _MSC_VER
#pragma init_seg(user) // main.cpp chose an earlier one.
#endif

namespace {

std::optional<Emulator::RunOptions> g_run;

// As the emulator's static initializers read theirs.
const bool g_early = std::getenv("KYTY_TEST_EARLY") != nullptr;

void SetVariable(const char* name, const char* value) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	_putenv_s(name, value);
#else
	*value != '\0' ? setenv(name, value, 1) : unsetenv(name);
#endif
}

std::string Variable(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr ? value : "";
}

class ConfigFile: public testing::Test {
protected:
	void SetUp() override {
		std::filesystem::remove_all(m_root);
		AddFile("game/eboot.bin");
		std::filesystem::current_path(m_root);
		for (const char* name: {"KYTY_ASYNC_COMPUTE", "KYTY_SHADER_THREADS", "KYTY_READ_AHEAD",
		                        "KYTY_AUTO_PAUSE_WAIT_WORDS", "KYTY_AUTO_PAUSE_DRAW_WORDS",
		                        "KYTY_AUTO_PAUSE_SUM_WORDS", "KYTY_AUTO_PAUSE_SKIP",
		                        "KYTY_ASYNC_SKIP_NONPAUSING", "KYTY_PERF_LOG", "KYTY_LAZY_LRU",
		                        "KYTY_BACKGROUND_SHADERS", "KYTY_PIPELINES_ON_DEMAND",
		                        "KYTY_PACED_CACHE_SAVE",
		                        "KYTY_LAST_PARTICLE_COUNT", "KYTY_CHEAT_MENU",
		                        "KYTY_ASYNC_EARLY_LABELS",
		                        "KYTY_UPSCALE_GUARD",
		                        "KYTY_SNORM_IMAGE_CLEARS",
		                        "KYTY_NARROW_IMAGE_STAGES",
		                        "KYTY_SKIP_EMPTY_SUBMITS",
		                        "KYTY_LOAD_IN_PLACE",
		                        "KYTY_EMITTER_LOADS",
		                        "KYTY_CHUNKS",
		                        "KYTY_FSR4",
		                        "KYTY_FSR_MODEL",
		                        "KYTY_MAX_FPS",
		                        "KYTY_RT_EARLY",
		                        "KYTY_UNIFORM_DESCRIPTORS",
		                        "KYTY_VECTOR_LOADS",
		                        "KYTY_DRAW_SPIN",
		                        "KYTY_PROTECT_MAX_GAP_PAGES",
		                        "KYTY_BDA_MAX_GAP_PAGES",
		                        "KYTY_RELEASED_UPLOADS"}) {
			SetVariable(name, "");
		}
	}
	void TearDown() override {
		std::filesystem::current_path(m_start);
		std::filesystem::remove_all(m_root);
	}

	void AddFile(const std::filesystem::path& name, std::string_view text = "") {
		std::filesystem::create_directories((m_root / name).parent_path());
		std::ofstream(m_root / name, std::ios::binary) << text;
	}

	// The exit code; the options are in g_run if the game would have started.
	int Launch(const std::vector<std::string>& args = {}) {
		g_run.reset();
		LoadConfig(args);
		testing::internal::CaptureStdout();
		const int code = Main(args);
		m_output       = testing::internal::GetCapturedStdout();
		return code;
	}
	int LaunchWith(std::string_view config, const std::vector<std::string>& args = {}) {
		AddFile("config.json", config);
		return Launch(args);
	}
	bool Printed(std::string_view text) const { return m_output.find(text) != std::string::npos; }

	const std::filesystem::path m_start = std::filesystem::current_path();
	const std::filesystem::path m_root =
	    std::filesystem::temp_directory_path() / "kyty_config_file_tests";
	std::string m_output;
};

TEST(ConfigFileEarly, VariablesAreSetBeforeStaticInitializers) {
	if (!std::filesystem::exists("config.json")) {
		GTEST_SKIP() << "needs the working directory of the CMake test";
	}
	EXPECT_TRUE(g_early);
}

TEST_F(ConfigFile, FullExample) {
	AddFile("game_patch.json", "{}");
	ASSERT_EQ(LaunchWith(R"({
  "version": 1,
  "game": { "folder": "game", "updateFolder": "", "patch": "game_patch.json", "addContentFolder": "", "language": 1, "skipIntro": true, "userName": "Kyty" },
  "display": { "width": 2560, "height": 1440, "fullscreen": true, "hideCursor": true, "hdr": false, "stretch": false, "presentMode": "Mailbox", "gpu": -1, "vblankFrequency": 60, "flipsWhenReady": true, "maxFps": 34, "reflex": "boost", "overlay": true },
  "upscaling": {
    "dlss": { "enabled": true, "folder": "", "preset": "" },
    "fsr": { "enabled": true, "model": "int8-lite", "folder": "" },
    "frameGeneration": { "enabled": true, "method": "dlss", "multiplier": 3, "maxPercent": 20, "overlayPercent": 50 },
    "streamline": { "folder": "nvidia" }
  },
  "graphics": { "rayTracing": true, "skipTextureLevels": 1, "readbackLinearImages": true, "asyncCompute": false, "tessellation": false, "occlusionQueries": false, "relaxedShaderFloat": false, "lastParticleCount": true },
  "advanced": {
    "asyncEarlyLabels": false, "upscaleGuard": 2, "fastImageClears": false, "narrowImageStages": true, "skipEmptySubmits": false, "loadInPlace": true, "emitterLoads": 3,
    "rayTracingEarly": false, "uniformDescriptors": true, "vectorLoads": false, "drawSpin": 100, "protectGapPages": 0, "uploadGapPages": 48, "releasedUploads": false, "chunks": 2
  },
  "gpuBackend": {
    "deviceBlockMb": 32, "strictBudgetGc": false, "keepRenderTargets": false, "vramBudgetMb": 6000, "pipeCapacityMb": 8, "pipeSpinUs": 50, "sampleGameThread": true,
    "asyncCompute": false, "pushDescriptorMode": "verify", "lazyLinearReadback": false, "promptImageReadback": false, "queriesOnCard": false, "imageFills": false, "generalLayouts": true, "trueCardTimes": true, "signalSections": true, "skipUnreadPasses": false,
    "gpuProfileGroups": true, "gpuDebugLabels": true, "cpuSampleStride": 0,
    "memoryPriority": false, "texturePriority": 25, "forceDescriptorPool": true, "imageHeapSlots": 2048,
    "vmemLateCloses": false, "vmemProtectMaxGapPages": 16, "vmemLoadInPlace": false, "vmemStoreInPlace": false, "vmemFastWrites": false, "vmemOpenUnlocked": false, "vmemOpenAfterWrites": 64, "storeRuns": 2, "storeSites": 1, "storeSiteLimit": 50, "readSites": 1, "bufferReservePercent": 10, "bufferGrowth": 1, "keptTexturesMb": 700, "moveBlocks": 2, "oldTargetFrames": 20, "uploadQueue": 1, "earlyResults": 1,
    "drawBatch": 3, "drawWorthWaking": 6, "drawPriority": 0, "finishBuffers": 1, "runsPastWaits": 2, "parallelDraws": 2, "repeatDispatches": 2, "processorListsFirst": 0, "drawPipe": true, "submitBetweenPasses": false, "faultWindowKb": 32
  },
  "shaders": {
    "cache": true, "list": true, "pacedCacheSave": false, "otherLists": { "seconds": 90, "minKb": 4, "background": false }, "background": false, "onDemand": false, "threads": 8, "readAhead": true,
    "pauseOnCompile": { "mode": "auto", "auto": { "waitWords": 90000, "drawWords": 90000, "sumWords": 270000, "leaveOutDraws": true, "skipNonPausing": true } }
  },
  "audio": { "output": "TV", "3d": false, "microphone": "" },
  "controller": { "lightColor": "", "vibration": 100, "speakerVolume": 50, "keyboardPlayer": 0, "keymap": { "Square": "Mouse:Left", "Pad:Square": "West", "MouseLook": "On" } },
  "trophies": { "notifications": true, "seconds": 6 },
  "cpu": { "amd": false },
  "cheats": { "menu": true },
  "log": { "output": "Silent", "file": "_kyty.txt", "performance": false },
  "arguments": [],
  "environment": {},
  "launcher": { "anything": [1, 2] }
})"),
	          0);
	EXPECT_EQ(m_output, "");
	ASSERT_TRUE(g_run.has_value());
	const auto& config = g_run->config;
	EXPECT_TRUE(std::filesystem::equivalent(g_run->app0_dir, m_root / "game"));
	ASSERT_EQ(g_run->game_patches.size(), 1u);
	EXPECT_TRUE(std::filesystem::equivalent(g_run->game_patches[0], m_root / "game_patch.json"));
	EXPECT_EQ(g_run->elf, "/app0/eboot.bin");
	EXPECT_EQ(config.screen_width, 2560u);
	EXPECT_EQ(config.gpu_index, -1);
	EXPECT_TRUE(config.fullscreen_enabled && config.fsr3_to_dlss && config.native_rt && config.flips_when_ready);
	EXPECT_TRUE(config.skip_notice_screen && !config.splash_enabled && config.trophy_enabled);
	EXPECT_EQ(config.frame_generation_method, Config::FrameGenerationMethod::DLSS);
	EXPECT_EQ(config.frame_generation_multiplier, 3u);
	EXPECT_EQ(config.reflex, Config::ReflexMode::Boost);
	EXPECT_EQ(config.streamline_folder, std::filesystem::current_path() / "nvidia");
	EXPECT_TRUE(config.auto_pause_on_compile && !config.hdr_enabled);
	EXPECT_EQ(config.keymap, (Config::Keymap {"Square=Mouse:Left", "Pad:Square=West", "MouseLook=On"}));
	const auto& gpu = config.gpu_backend;
	EXPECT_EQ(gpu.device_block_mb, 32u);
	EXPECT_EQ(gpu.vram_budget_mb, 6000u);
	EXPECT_EQ(gpu.pipe_capacity_mb, 8u);
	EXPECT_EQ(gpu.pipe_spin_us, 50u);
	EXPECT_EQ(gpu.cpu_sample_stride, 0u);
	EXPECT_EQ(gpu.push_descriptor_mode, Kyty::GpuV2::PushDescriptorMode::Verify);
	EXPECT_FALSE(gpu.strict_budget_gc);
	EXPECT_FALSE(gpu.keep_render_targets);
	EXPECT_FALSE(gpu.async_compute);
	EXPECT_FALSE(gpu.lazy_linear_readback);
	EXPECT_FALSE(gpu.prompt_image_readback);
	EXPECT_FALSE(gpu.queries_on_card);
	EXPECT_FALSE(gpu.image_fills);
	EXPECT_TRUE(gpu.general_layouts);
	EXPECT_TRUE(gpu.true_card_times);
	EXPECT_TRUE(gpu.signal_sections && !gpu.skip_unread_passes);
	EXPECT_TRUE(gpu.gpu_profile_groups);
	EXPECT_TRUE(gpu.gpu_debug_labels);
	EXPECT_TRUE(gpu.sample_game_thread);
	EXPECT_FALSE(gpu.enable_memory_priority);
	EXPECT_EQ(gpu.texture_priority, 25u);
	EXPECT_TRUE(gpu.force_descriptor_pool);
	EXPECT_EQ(gpu.image_heap_slots, 2048u);
	EXPECT_FALSE(gpu.vmem_late_closes);
	EXPECT_EQ(gpu.vmem_protect_max_gap_pages, 16u);
	EXPECT_FALSE(gpu.vmem_load_in_place);
	EXPECT_FALSE(gpu.vmem_store_in_place);
	EXPECT_FALSE(gpu.vmem_fast_writes);
	EXPECT_FALSE(gpu.vmem_open_unlocked);
	EXPECT_EQ(gpu.vmem_open_after_writes, 64u);
	EXPECT_EQ(gpu.store_runs, 2u);
	EXPECT_EQ(gpu.store_sites, 1u);
	EXPECT_EQ(gpu.store_site_limit, 50u);
	EXPECT_EQ(gpu.read_sites, 1u);
	EXPECT_EQ(gpu.buffer_reserve_percent, 10u);
	EXPECT_EQ(gpu.buffer_growth, 1u);
	EXPECT_EQ(gpu.kept_textures_mb, 700u);
	EXPECT_EQ(gpu.move_blocks, 2u);
	EXPECT_EQ(gpu.old_target_frames, 20u);
	EXPECT_EQ(gpu.upload_queue, 1u);
	EXPECT_EQ(gpu.early_results, 1u);
	EXPECT_EQ(gpu.draw_batch, 3u);
	EXPECT_EQ(gpu.draw_worth_waking, 6u);
	EXPECT_EQ(gpu.draw_priority, 0u);
	EXPECT_EQ(gpu.finish_buffers, 1u);
	EXPECT_EQ(gpu.runs_past_waits, 2u);
	EXPECT_EQ(gpu.parallel_draws, 2u);
	EXPECT_EQ(gpu.repeat_dispatches, 2u);
	EXPECT_EQ(gpu.processor_lists_first, 0u);
	EXPECT_TRUE(gpu.draw_pipe);
	EXPECT_FALSE(gpu.submit_between_passes);
	EXPECT_EQ(gpu.fault_window_kb, 32u);
	EXPECT_FALSE(config.background_shaders_enabled);
	EXPECT_EQ(Variable("KYTY_BACKGROUND_SHADERS"), "0");
	EXPECT_EQ(Variable("KYTY_PACED_CACHE_SAVE"), "0");
	EXPECT_FALSE(config.pipelines_on_demand);
	EXPECT_TRUE(config.other_shader_lists_seconds == 90u && !config.other_shader_lists_background);
	EXPECT_EQ(Variable("KYTY_ASYNC_COMPUTE"), "0");
	EXPECT_EQ(Variable("KYTY_LAST_PARTICLE_COUNT"), "1");
	EXPECT_EQ(Variable("KYTY_SHADER_THREADS"), "8");
	EXPECT_EQ(Variable("KYTY_READ_AHEAD"), "1");
	EXPECT_EQ(Variable("KYTY_AUTO_PAUSE_WAIT_WORDS"), "90000");
	EXPECT_EQ(Variable("KYTY_AUTO_PAUSE_DRAW_WORDS"), "90000");
	EXPECT_EQ(Variable("KYTY_AUTO_PAUSE_SUM_WORDS"), "270000");
	EXPECT_EQ(Variable("KYTY_AUTO_PAUSE_SKIP"), "1");
	EXPECT_EQ(Variable("KYTY_ASYNC_SKIP_NONPAUSING"), "1");
	EXPECT_EQ(Variable("KYTY_ASYNC_EARLY_LABELS"), "0");
	EXPECT_EQ(Variable("KYTY_UPSCALE_GUARD"), "2");
	EXPECT_EQ(Variable("KYTY_SNORM_IMAGE_CLEARS"), "0");
	EXPECT_EQ(Variable("KYTY_NARROW_IMAGE_STAGES"), "1");
	EXPECT_EQ(Variable("KYTY_SKIP_EMPTY_SUBMITS"), "0");
	EXPECT_EQ(Variable("KYTY_LOAD_IN_PLACE"), "1");
	EXPECT_EQ(Variable("KYTY_EMITTER_LOADS"), "3");
	EXPECT_EQ(Variable("KYTY_CHUNKS"), "2");
	EXPECT_EQ(Variable("KYTY_FSR4"), "1");
	EXPECT_EQ(Variable("KYTY_FSR_MODEL"), "int8-lite");
	EXPECT_EQ(Variable("KYTY_MAX_FPS"), "34");
	EXPECT_EQ(Variable("KYTY_CHEAT_MENU"), "1");
	EXPECT_EQ(Variable("KYTY_RT_EARLY"), "0");
	EXPECT_EQ(Variable("KYTY_UNIFORM_DESCRIPTORS"), "1");
	EXPECT_EQ(Variable("KYTY_VECTOR_LOADS"), "0");
	EXPECT_EQ(Variable("KYTY_DRAW_SPIN"), "100");
	EXPECT_EQ(Variable("KYTY_PROTECT_MAX_GAP_PAGES"), "0");
	EXPECT_EQ(Variable("KYTY_BDA_MAX_GAP_PAGES"), "48");
	EXPECT_EQ(Variable("KYTY_RELEASED_UPLOADS"), "0");
	EXPECT_EQ(Variable("KYTY_PERF_LOG"), "0");

	ASSERT_EQ(Launch({"--background-shaders", "--pipelines-on-demand"}), 0);
	EXPECT_TRUE(g_run->config.background_shaders_enabled && g_run->config.pipelines_on_demand);
}

TEST_F(ConfigFile, LaterSourcesWin) {
	AddFile("other/eboot.bin");
	AddFile("other.json", "{}");
	SetVariable("KYTY_SHADER_THREADS", "3");
	// The file's own game and patch are gone, which only matters without the command line's.
	const std::string_view config = R"({
		"game": { "folder": "gone", "patch": "gone.json", "addContentFolder": "add" },
		"display": { "width": 1920, "height": 1080, "fullscreen": true },
		"trophies": { "notifications": false },
		"shaders": { "threads": 8, "readAhead": true },
		"environment": { "KYTY_READ_AHEAD": 2, "KYTY_LAZY_LRU": "0" },
		"arguments": ["--screen-height", "1200", "--vr"] })";
	ASSERT_EQ(LaunchWith(config, {"--game", "other", "--game-patch", "other.json", "--addcont-dir",
	                              "mine", "--screen-width", "800", "--no-fullscreen",
	                              "--trophy-notifications"}),
	          0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->app0_dir, "other");
	EXPECT_EQ(g_run->game_patches, (std::vector<std::filesystem::path> {"other.json"}));
	EXPECT_EQ(g_run->addcont_dir, "mine");
	EXPECT_EQ(g_run->config.screen_width, 800u);
	EXPECT_EQ(g_run->config.screen_height, 1200u);
	EXPECT_EQ(g_run->config.vblank_frequency, 60u);
	EXPECT_TRUE(!g_run->config.fullscreen_enabled && g_run->config.vr_enabled);
	EXPECT_TRUE(g_run->config.trophy_enabled);
	EXPECT_EQ(Variable("KYTY_SHADER_THREADS"), "3");
	EXPECT_EQ(Variable("KYTY_READ_AHEAD"), "2");
	EXPECT_EQ(Variable("KYTY_LAZY_LRU"), "0");

	AddFile("more.json", "{}");
	ASSERT_EQ(Launch({"--game", "other", "--game-patch", "other.json", "--game-patch", "more.json"}), 0);
	EXPECT_EQ(g_run->game_patches, (std::vector<std::filesystem::path> {"other.json", "more.json"}));

	EXPECT_EQ(Launch(), 1);
	EXPECT_TRUE(Printed("wrong value for game.folder"));
	// A guest program's arguments are not the emulator's.
	EXPECT_EQ(Launch({"--game", "other", "--game-patch", "other.json", "--guest-exec",
	                  "/app0/b.elf", "--config", "x"}),
	          0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->elf, "/app0/b.elf");
	EXPECT_EQ(g_run->config.guest_arguments, (std::vector<std::string> {"--config", "x"}));
}

TEST_F(ConfigFile, EveryFlagCanBeUndone) {
	for (const auto& flag: FLAGS) {
		const std::string name(flag.name);
		const auto opposite = flag.value ? "--no-" + name.substr(2) : "--" + name.substr(5);
		ASSERT_EQ(Launch({name, opposite}), 0) << name;
		EXPECT_EQ(flag.In(g_run->config), !flag.value) << name;
	}
	EXPECT_EQ(Launch({"--no-screen-width"}), 1);
}

TEST_F(ConfigFile, GpuBackendDefaultsAndLimits) {
	ASSERT_EQ(LaunchWith(R"({ "gpuBackend": { "deviceBlockMb": 1000, "pipeSpinUs": 7 } })",
	                     {"--gpu-pipe-spin-us", "99999", "--gpu-pipe-capacity-mb", "9",
	                      "--gpu-image-heap-slots", "99999", "--gpu-texture-priority", "101", "--gpu-vmem-protect-max-gap-pages", "5000",
	                      "--no-gpu-vmem-fast-writes", "--gpu-vmem-open-after-writes", "0", "--gpu-store-runs", "9", "--gpu-store-sites", "9", "--gpu-store-site-limit", "0", "--gpu-read-sites", "9", "--gpu-buffer-reserve-percent", "900", "--gpu-buffer-growth", "9", "--gpu-kept-textures-mb", "9000", "--gpu-move-blocks", "9", "--gpu-old-target-frames", "900", "--gpu-upload-queue", "9", "--gpu-early-results", "9", "--gpu-push-descriptor-mode", "Incremental"}),
	          0);
	EXPECT_EQ(g_run->config.gpu_backend.push_descriptor_mode, Kyty::GpuV2::PushDescriptorMode::Incremental);
	EXPECT_EQ(Kyty::GpuV2::GpuV2Config {}.push_descriptor_mode, Kyty::GpuV2::PushDescriptorMode::Off);
	EXPECT_FALSE(g_run->config.gpu_backend.gpu_profile_groups);
	EXPECT_TRUE(g_run->config.gpu_backend.async_compute && !g_run->config.gpu_backend.gpu_debug_labels &&
	            !g_run->config.gpu_backend.sample_game_thread);
	EXPECT_TRUE(g_run->config.gpu_backend.enable_memory_priority &&
	            !g_run->config.gpu_backend.force_descriptor_pool);
	EXPECT_TRUE(g_run->config.gpu_backend.image_fills);
	EXPECT_FALSE(g_run->config.gpu_backend.general_layouts);
	EXPECT_FALSE(g_run->config.gpu_backend.true_card_times);
	EXPECT_TRUE(!g_run->config.gpu_backend.signal_sections && g_run->config.gpu_backend.skip_unread_passes);
	Config::Initialize();
	Config::Load(g_run->config);
	const auto gpu = Config::GetGpuBackendConfig();
	Config::Shutdown();
	EXPECT_EQ(gpu.device_block_mb, 64u);
	EXPECT_EQ(gpu.pipe_spin_us, 10000u);
	EXPECT_EQ(gpu.pipe_capacity_mb, 16u);
	EXPECT_EQ(gpu.vram_budget_mb, 0u);
	EXPECT_EQ(gpu.image_heap_slots, 65536u);
	EXPECT_EQ(gpu.texture_priority, 100u);
	EXPECT_EQ(Kyty::GpuV2::GpuV2Config {}.texture_priority, 50u);
	EXPECT_EQ(gpu.vmem_protect_max_gap_pages, 1024u);
	EXPECT_EQ(gpu.vmem_open_after_writes, 2u);
	EXPECT_EQ(gpu.store_runs, 2u);
	EXPECT_TRUE(gpu.upload_queue == 2u && Kyty::GpuV2::GpuV2Config {}.upload_queue == 0u);
	EXPECT_TRUE(gpu.early_results == 2u && Kyty::GpuV2::GpuV2Config {}.early_results == 0u);
	EXPECT_TRUE(gpu.vmem_open_unlocked && gpu.vmem_late_closes && gpu.vmem_load_in_place && gpu.vmem_store_in_place &&
	            !gpu.vmem_fast_writes);
	EXPECT_EQ(Kyty::GpuV2::GpuV2Config {}.vmem_protect_max_gap_pages, 64u);
	EXPECT_EQ(Kyty::GpuV2::GpuV2Config {}.vmem_open_after_writes, 2u);
	EXPECT_EQ(Kyty::GpuV2::GpuV2Config {}.store_runs, 0u);
	EXPECT_EQ(gpu.store_sites, 3u);
	EXPECT_EQ(gpu.store_site_limit, 1u);
	EXPECT_TRUE(gpu.read_sites == 1u && Kyty::GpuV2::GpuV2Config {}.read_sites == 0u);
	EXPECT_EQ(gpu.buffer_reserve_percent, 100u);
	EXPECT_EQ(gpu.buffer_growth, 1u);
	EXPECT_EQ(Kyty::GpuV2::GpuV2Config {}.buffer_growth, 1u);
	EXPECT_EQ(gpu.kept_textures_mb, 4096u);
	EXPECT_EQ(gpu.move_blocks, 2u);
	EXPECT_EQ(gpu.old_target_frames, 80u);
	EXPECT_EQ(Kyty::GpuV2::GpuV2Config {}.store_sites, 3u);
}

// Files of versions 0.5 still have them.
TEST_F(ConfigFile, GpuBackendSettingsThatAreGoneAreLeftOut) {
	ASSERT_EQ(LaunchWith(R"({ "gpuBackend": { "allowFullKeptCut": true, "uploadRingMb": 32, "scalarPublishRing": true,
	                          "scalarRingSlots": 256, "vramBudgetMb": 5000 } })"),
	          0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->config.gpu_backend.vram_budget_mb, 5000u);
	for (const auto* name: {"gpuBackend.allowFullKeptCut", "gpuBackend.uploadRingMb", "gpuBackend.scalarPublishRing",
	                        "gpuBackend.scalarRingSlots"}) {
		EXPECT_TRUE(Printed(name)) << name << m_output;
	}
	EXPECT_FALSE(Printed("vramBudgetMb"));
}

TEST_F(ConfigFile, RelativePathsCountFromTheFile) {
	AddFile("there/games/yotei/eboot.bin");
	AddFile("there/dlss/nvngx_dlss.dll");
	AddFile("there/amd_fidelityfx_loader_vk.dll");
	AddFile("there/streamline/sl.interposer.dll");
	AddFile("there/settings.json", R"({ "game": { "folder": "games/yotei" },
		"log": { "file": "logs/a.txt" }, "arguments": ["--shader-log-folder", "s"] })");
	const std::vector<std::string> args {"--config", "there/settings.json"};
	ASSERT_EQ(Launch(args), 0);
	const auto there = std::filesystem::absolute("there");
	EXPECT_EQ(g_run->app0_dir, there / "games/yotei");
	EXPECT_EQ(g_run->config.printf_output_file, there / "logs/a.txt");
	EXPECT_EQ(g_run->config.shader_log_folder, there / "s");
	EXPECT_EQ(g_run->config.dlss_folder, there / "dlss");
	EXPECT_EQ(g_run->config.fsr_folder, there);
	EXPECT_EQ(g_run->config.streamline_folder, there / "streamline");

	AddFile("there/settings.json", R"({ "upscaling": { "dlss": { "folder": "mine" } } })");
	EXPECT_EQ(Launch(args), 1) << "no game beside that file";
	AddFile("there/game/eboot.bin");
	ASSERT_EQ(Launch(args), 0);
	EXPECT_EQ(g_run->app0_dir, there / "game");
	EXPECT_EQ(g_run->config.dlss_folder, there / "mine");
}

TEST_F(ConfigFile, ChecksFrameGenerationWithoutAGame) {
	std::filesystem::remove(m_root / "game/eboot.bin");
	EXPECT_EQ(LaunchWith(R"({ "upscaling": { "streamline": { "folder": "sl" } } })", {"--frame-generation-check"}), 0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->config.streamline_folder, std::filesystem::current_path() / "sl");
}

TEST_F(ConfigFile, DisplayAndIntroDefaultsCanBeOverridden) {
	ASSERT_EQ(Launch(), 0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_TRUE(g_run->config.fullscreen_enabled);
	EXPECT_FALSE(g_run->config.hdr_enabled);
	EXPECT_TRUE(g_run->config.skip_notice_screen);
	EXPECT_FALSE(g_run->config.splash_enabled);

	ASSERT_EQ(LaunchWith(R"({
		"display": { "fullscreen": false, "hdr": true },
		"game": { "skipIntro": false }
	})"), 0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_FALSE(g_run->config.fullscreen_enabled);
	EXPECT_TRUE(g_run->config.hdr_enabled);
	EXPECT_FALSE(g_run->config.skip_notice_screen);
	EXPECT_TRUE(g_run->config.splash_enabled);
}

TEST_F(ConfigFile, StartsWithoutArguments) {
	EXPECT_EQ(Launch(), 0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->app0_dir, "game");
	EXPECT_EQ(g_run->config.frame_generation_method, Config::FrameGenerationMethod::FSR);
	std::filesystem::remove(m_root / "game/eboot.bin");
	EXPECT_EQ(Launch(), 0);
	EXPECT_FALSE(g_run.has_value());
	EXPECT_TRUE(Printed("Options:"));
	EXPECT_EQ(LaunchWith(R"({ "game": { "folder": "game" } })"), 1);
	EXPECT_TRUE(Printed("eboot.bin") && Printed("game.folder"));
	EXPECT_EQ(Launch({"--config", "gone.json"}), 1);
	EXPECT_TRUE(Printed("gone.json: cannot be read"));
}

TEST_F(ConfigFile, UpdateFolder) {
	AddFile("there/update/readme.txt");
	AddFile("there/game/eboot.bin");
	AddFile("there/settings.json", R"({ "game": { "updateFolder": "update" } })");
	const std::vector<std::string> args {"--config", "there/settings.json"};
	const auto                     there = std::filesystem::absolute("there");
	ASSERT_EQ(Launch(args), 0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->update_dir, there / "update");

	// Only the update has eboot.bin: for the default folder, a given one, and in any order.
	std::filesystem::remove("there/game/eboot.bin");
	EXPECT_EQ(Launch(args), 1) << "no eboot.bin at all";
	EXPECT_FALSE(g_run.has_value());
	AddFile("there/update/eboot.bin");
	ASSERT_EQ(Launch(args), 0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->app0_dir, there / "game");
	EXPECT_EQ(g_run->elf, "/app0/eboot.bin");
	EXPECT_EQ(Launch({"--config", "there/settings.json", "--game", "there/game"}), 0);
	EXPECT_EQ(Launch({"--game", "there/game", "--update-dir", "there/update"}), 0);
	EXPECT_EQ(Launch({"--game", "there/game"}), 1);
	EXPECT_TRUE(Printed("does not contain eboot.bin"));

	EXPECT_EQ(LaunchWith(R"({ "game": { "updateFolder": "gone" } })"), 1);
	EXPECT_TRUE(Printed("existing folder: gone") && Printed("game.updateFolder"));
	ASSERT_EQ(Launch({"--update-dir", "there/update"}), 0) << "the command line's wins";
	ASSERT_TRUE(g_run.has_value());
	EXPECT_EQ(g_run->update_dir, "there/update");
	EXPECT_EQ(Launch({"--update-dir", "gone"}), 1);
	EXPECT_TRUE(Printed("--update-dir must point to an existing folder: gone"));
	EXPECT_EQ(Launch({"--update-dir", "there/update", "--update-dir", "there/update"}), 1);
	EXPECT_TRUE(Printed("only be specified once"));
}

TEST_F(ConfigFile, ReflexIsOffUnlessChosen) {
	ASSERT_EQ(LaunchWith("{}"), 0);
	EXPECT_EQ(g_run->config.reflex, Config::ReflexMode::Off);
	ASSERT_EQ(LaunchWith(R"({ "display": { "reflex": "on" } })"), 0);
	EXPECT_EQ(g_run->config.reflex, Config::ReflexMode::On);
	ASSERT_EQ(LaunchWith(R"({ "display": { "reflex": "on" } })", {"--reflex", "Off"}), 0);
	EXPECT_EQ(g_run->config.reflex, Config::ReflexMode::Off);
}

TEST_F(ConfigFile, UnknownKeysWarn) {
	EXPECT_EQ(LaunchWith(R"({ "future": { "a": 1 }, "display": { "Width": 5, "height": 900 } })"), 0);
	ASSERT_TRUE(g_run.has_value());
	EXPECT_TRUE(Printed("future, display.Width"));
	EXPECT_EQ(g_run->config.screen_width, 1280u);
	EXPECT_EQ(g_run->config.screen_height, 900u);
}

TEST_F(ConfigFile, WrongValuesNameTheKey) {
	const std::pair<const char*, const char*> cases[] = {
	    {R"({ "display": { "width": "wide" } })", "display.width"},
	    {R"({ "display": { "width": 0 } })", "display.width"},
	    {R"({ "display": { "width": 1.5 } })", "display.width"},
	    {R"({ "display": { "fullscreen": 1 } })", "display.fullscreen"},
	    {R"({ "display": { "presentMode": "Fast" } })", "display.presentMode"},
	    {R"({ "display": { "reflex": "fast" } })", "display.reflex"},
	    {R"({ "display": 5 })", "display must"},
	    {R"({ "game": { "patch": "gone.json" } })", "game.patch"},
	    {R"({ "upscaling": { "dlss": { "preset": "Z" } } })", "upscaling.dlss.preset"},
	    {R"({ "upscaling": { "frameGeneration": { "method": "amd" } } })", "upscaling.frameGeneration.method"},
	    {R"({ "upscaling": { "frameGeneration": { "multiplier": 5 } } })", "upscaling.frameGeneration.multiplier"},
	    {R"({ "shaders": { "threads": -1 } })", "shaders.threads"},
	    {R"({ "gpuBackend": { "deviceBlockMb": -1 } })", "gpuBackend.deviceBlockMb"},
	    {R"({ "gpuBackend": { "pushDescriptorMode": "on" } })", "gpuBackend.pushDescriptorMode"},
	    {R"({ "gpuBackend": { "asyncCompute": 1 } })", "gpuBackend.asyncCompute"},
	    {R"({ "gpuBackend": { "vramBudgetMb": true } })", "gpuBackend.vramBudgetMb"},
	    {R"({ "shaders": { "pauseOnCompile": { "mode": "on" } } })", "shaders.pauseOnCompile.mode"},
	    {R"({ "controller": { "keymap": { "Cross": 3 } } })", "controller.keymap.Cross"},
	    {R"({ "environment": { "PATH": "x" } })", "environment.PATH"},
	    {R"({ "arguments": ["--no-such-option", "1"] })", "arguments"},
	    {R"({ "arguments": "--vr" })", "arguments"},
	    {R"({ "display": )", "not valid JSON"},
	    {R"([])", "not valid JSON"},
	};
	for (const auto& [config, text]: cases) {
		EXPECT_EQ(LaunchWith(config), 1) << config;
		EXPECT_FALSE(g_run.has_value()) << config;
		EXPECT_TRUE(Printed(text)) << config << m_output;
		EXPECT_FALSE(Printed("Options:")) << config;
	}
}

TEST_F(ConfigFile, PauseOnCompile) {
	const auto pause = [this](const char* mode, const std::vector<std::string>& args) {
		EXPECT_EQ(LaunchWith(fmt::format(R"({{ "shaders": {{ "pauseOnCompile": {{ "mode": "{}" }} }} }})",
		                                 mode),
		                     args),
		          0);
		return g_run->config.auto_pause_on_compile      ? "auto"
		       : g_run->config.pause_on_compile_enabled ? "always"
		                                                : "never";
	};
	EXPECT_STREQ(pause("", {}), "never");
	EXPECT_STREQ(pause("auto", {}), "auto");
	EXPECT_STREQ(pause("always", {}), "always");
	EXPECT_STREQ(pause("never", {}), "never");
	EXPECT_STREQ(pause("auto", {"--pause-on-compile"}), "always");
	EXPECT_STREQ(pause("always", {"--auto-pause-on-compile"}), "auto");
	EXPECT_STREQ(pause("never", {"--auto-pause-on-compile", "--pause-on-compile"}), "auto");
	EXPECT_STREQ(pause("auto", {"--no-pause-on-compile"}), "never");
	EXPECT_STREQ(pause("auto", {"--no-auto-pause-on-compile"}), "never");
	EXPECT_STREQ(pause("always", {"--no-pause-on-compile"}), "never");
}

} // namespace

namespace Emulator {
void Run(const RunOptions& options) {
	g_run = options;
}
int CheckFrameGeneration(const Config::ConfigOptions& config) {
	g_run.emplace().config = config;
	return 0;
}
} // namespace Emulator

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
