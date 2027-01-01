#include "emulator.h"

#include "common/abi.h"
#include "common/assert.h"
#include "common/debugBuild.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/guestPause.h"
#include "common/longFrames.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/singleton.h"
#include "common/stringUtils.h"
#include "common/subsystems.h"
#include "common/systemInfo.h"
#include "common/threads.h"
#include "graphics/host_gpu/renderer/upscaler/streamline.h"
#include "graphics/presentation/systemOverlay.h"
#include "graphics/presentation/window.h"
#include "kernel/fileSystem.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "kytyGitVersion.h"
#include "libs/agc.h"
#include "libs/audio.h"
#include "libs/controller.h"
#include "libs/libs.h"
#include "libs/network.h"
#include "loader/additionalContent.h"
#include "loader/runtimeLinker.h"
#include "loader/systemContent.h"

#include <SDL3/SDL.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <system_error>
#include <thread>

#if defined(__LLVM_INSTR_PROFILE_GENERATE)
extern "C" void __llvm_profile_set_filename(const char* name);
extern "C" int  __llvm_profile_write_file(void);
#endif

namespace Emulator {

static void PrintSystemInfo() {
	const Common::SystemInfo info = Common::GetSystemInfo();

#if defined(__APPLE__)
	static constexpr auto platform_name = "macOS";
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	static constexpr auto platform_name = "Windows";
#elif KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	static constexpr auto platform_name = "Linux";
#else
	static constexpr auto platform_name = "Unknown";
#endif

	LOGF("Build\n"
	     "  version: %s\n\n"
	     "Host\n"
	     "  os:      %s\n"
	     "  cpu:     %s\n"
	     "  threads: %u\n\n",
	     KYTY_BUILD_LABEL, platform_name, info.ProcessorName.c_str(),
	     std::thread::hardware_concurrency());
}

static void KytyClose() {
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();

	rt->Clear();

	LOGF("done!\n");

	Common::Subsystems::EmergencyShutdownActive();
}

static void MountOrCreateDir(const std::filesystem::path& dir, const std::string& point) {
	if (!Common::File::IsDirectoryExisting(dir)) {
		Common::File::CreateDirectories(dir);
	}

	EXIT_NOT_IMPLEMENTED(!Common::File::IsDirectoryExisting(dir));

	Libs::LibKernel::FileSystem::Mount(dir, point);
	auto dir_text = Common::PathToString(dir);
	LOGF("Mounted %s -> %s\n", point.c_str(), dir_text.c_str());
}

static void MountSandboxDirs() {
	std::string title_id;
	if (!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) {
		title_id = "UNKNOWN";
	}

	MountOrCreateDir("_DownloadData/" + title_id, "/download0");
	MountOrCreateDir("_TempData/" + title_id, "/temp0");
	MountOrCreateDir("_TempData/" + title_id, "/temp");
}

static void Init(const Config::ConfigOptions& cfg, const std::filesystem::path& app0_dir,
                 const std::filesystem::path& update_dir, Common::Subsystems& subsystems) {
	EXIT_IF(!Common::Thread::IsMainThread());

	subsystems.Initialize<Config::Lifecycle>();
	Config::Load(cfg);
	subsystems.Initialize<Log::Lifecycle>();
#ifdef KYTY_DEBUG_VALID_BUILD
	Common::DebugBuild::LogStart(cfg);
	Common::DebugBuild::UseShippedLayers(false);
#endif

	if (const auto param_json =
	        Common::File::PreferUpdate(update_dir, app0_dir, "sce_sys/param.json");
	    Common::File::IsFileExisting(param_json)) {
		Loader::SystemContentLoadParamSfo(param_json, app0_dir, update_dir);
	}
	if (cfg.splash_enabled) {
		Libs::Graphics::InitializeSplashScreen(app0_dir, update_dir);
	}

	// Initialization order is explicit; destruction is automatic and reversed.
	subsystems.Initialize<Libs::LibKernel::PthreadLifecycle>();
	subsystems.Initialize<Profiler::Lifecycle>();
	subsystems.Initialize<Libs::Network::Lifecycle>();
	subsystems.Initialize<Libs::LibKernel::Memory::Lifecycle>();
	subsystems.Initialize<Libs::LibKernel::FileSystem::Lifecycle>();
	subsystems.Initialize<Libs::Controller::Lifecycle>();
	subsystems.Initialize<Libs::Audio::Lifecycle>();
	subsystems.Initialize<Libs::Graphics::Lifecycle>();
	// Last, so shader warm-up never pauses and a shutdown releases the guest first.
	subsystems.Initialize<Common::GuestPause::Lifecycle>();
}

int CheckFrameGeneration(const Config::ConfigOptions& config) {
	Common::Subsystems subsystems;
	subsystems.Initialize<Config::Lifecycle>();
	Config::Load(config);
	subsystems.Initialize<Log::Lifecycle>();
	return Libs::Graphics::Streamline::Check();
}

static void LoadElf(const std::filesystem::path& elf, bool dbg_print_reloc = false,
                    const std::filesystem::path& save_name = {}) {
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();

	auto* program = rt->LoadProgram(
	    Libs::LibKernel::FileSystem::GetRealFilename(Common::PathToGenericString(elf)));

	if (dbg_print_reloc) {
		program->dbg_print_reloc = true;
	}

	if (!save_name.empty()) {
		rt->SaveProgram(program, Libs::LibKernel::FileSystem::GetRealFilename(
		                             Common::PathToGenericString(save_name)));
	}
}

#if defined(__LLVM_INSTR_PROFILE_GENERATE)
// The counters only grow, so the newest file has everything. Each write gets a name of its own: the
// runtime appends to a file it knows, and a process that dies here leaves the older files whole.
static void WriteProfile() {
	static std::mutex mutex;
	static int        number = 0;
	std::lock_guard   lock(mutex);
	std::error_code   error;
	Common::LongFrames::Watch(Common::LongFrames::Who::Profile);
	const Common::LongFrames::Scope writing(Common::LongFrames::Part::Profile);
	std::filesystem::create_directories("_Profile", error);
	__llvm_profile_set_filename(fmt::format("_Profile/%p-{:03}.profraw", number++).c_str());
	if (__llvm_profile_write_file() != 0) {
		Log::WriteToConsoleAndLog("Could not write the profile to _Profile\n");
	}
}
#endif

static std::filesystem::path AutoUltrawidePatch(const RunOptions& options, std::string_view title_id) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (!options.config.auto_ultrawide_enabled || !options.config.fullscreen_enabled ||
	    options.config.stretch_enabled || !options.game_patches.empty() || title_id != "PPSA26344") {
		return {};
	}
	std::string version;
	if (!Loader::SystemContentParamSfoGetString("APP_VER", &version) || version != "02.002.000") {
		return {};
	}

	const bool video_active = (SDL_WasInit(SDL_INIT_VIDEO) & SDL_INIT_VIDEO) != 0;
	if (!video_active && !SDL_InitSubSystem(SDL_INIT_VIDEO)) {
		return {};
	}
	const auto* desktop = SDL_GetDesktopDisplayMode(SDL_GetPrimaryDisplay());
	const bool matches = desktop != nullptr && desktop->w == 3440 && desktop->h == 1440;
	if (!video_active) {
		SDL_QuitSubSystem(SDL_INIT_VIDEO);
	}
	const auto* base = SDL_GetBasePath();
	if (matches && base != nullptr) {
		const auto patch = Common::PathFromUtf8(base) / "game_patches" /
		                   "yotei-auto-3440x1440-v2.002.json";
		if (Common::File::IsFileExisting(patch)) {
			LOGF("Detected 3440x1440 desktop; checking bundled Yotei ultrawide patch\n");
			return patch;
		}
	}
#else
	(void)options;
	(void)title_id;
#endif
	return {};
}

static void Execute(const std::vector<std::filesystem::path>& game_patches) {
	std::thread([game_patches] {
		Common::Singleton<Loader::RuntimeLinker>::Instance()->Execute(game_patches);
	}).detach();
	Libs::Graphics::WindowRun();
#ifdef KYTY_DEBUG_VALID_BUILD
	Common::DebugBuild::BeforeExit(); // A summary, or the rest of a report.
#endif
	std::quick_exit(0);
}

void Run(const RunOptions& options) {
	if (options.app0_dir.empty()) {
		EXIT("app0 directory is required\n");
	}

	if (options.elf.empty()) {
		EXIT("ELF is required\n");
	}

	Common::Subsystems subsystems(true);
	Init(options.config, options.app0_dir, options.update_dir, subsystems);

	PrintSystemInfo();
	if (const auto awake = Common::Thread::KeepProcessAwake(); !awake.empty()) {
		Log::WriteToConsoleAndLog(awake + "\n");
	}
	std::string title_id;
	Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id);
	if (title_id.empty()) {
		std::string content_id;
		if (Loader::SystemContentParamSfoGetString("CONTENT_ID", &content_id) &&
		    content_id.size() == 36 && content_id[6] == '-' && content_id[16] == '_') {
			title_id = content_id.substr(7, 9);
		}
	}
	if (!title_id.empty()) {
		std::string version;
		Loader::SystemContentParamSfoGetString("APP_VER", &version);
		Log::WriteToConsoleAndLog(fmt::format("Title ID: {}, version {}, {} of {}\n", title_id,
		                                      version.empty() ? "unknown" : version, KYTY_BUILD_LABEL,
		                                      __DATE__));
	}

	int ok = atexit(KytyClose);
	EXIT_NOT_IMPLEMENTED(ok != 0);

	// Guest threads are still running, so skip KytyClose() and only flush emergency state.
	ok = at_quick_exit(Common::Subsystems::EmergencyShutdownActive);
	EXIT_NOT_IMPLEMENTED(ok != 0);

#if defined(__LLVM_INSTR_PROFILE_GENERATE)
	// The profile runtime only writes at a normal exit, which quick_exit skips.
	ok = at_quick_exit(WriteProfile);
	EXIT_NOT_IMPLEMENTED(ok != 0);
	std::thread([] {
		for (;;) {
			std::this_thread::sleep_for(std::chrono::seconds(30));
			WriteProfile();
		}
	}).detach();
#endif

	// /hostapp mounts the same folder writable.
	Libs::LibKernel::FileSystem::Mount(options.app0_dir, "/app0", true, options.update_dir);
	Libs::LibKernel::FileSystem::Mount(options.app0_dir, "/hostapp", false, options.update_dir);

	MountSandboxDirs();

	Loader::AddContentLoad(options.addcont_dir, options.addcont, title_id);
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();
	Libs::InitAll(rt->Symbols());

	LoadElf(options.elf);

	auto game_patches = options.game_patches;
	if (auto patch = AutoUltrawidePatch(options, title_id); !patch.empty()) {
		game_patches.push_back(std::move(patch));
	}
	Execute(game_patches);
}

} // namespace Emulator
