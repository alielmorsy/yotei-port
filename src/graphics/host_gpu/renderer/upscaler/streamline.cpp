#include "graphics/host_gpu/renderer/upscaler/streamline.h"

#include "common/emulatorConfig.h"
#include "common/frameLatency.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "graphics/presentation/framePacing.h"

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_loadso.h>
#include <SDL3/SDL_vulkan.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <string_view>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
//
#include <softpub.h>
#include <wintrust.h>
#ifdef MemoryBarrier
#undef MemoryBarrier
#endif
#endif

namespace Libs::Graphics::Streamline {
namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* LIBRARY  = "sl.interposer.dll";
constexpr Viewport    VIEWPORT = {};

Functions         g_api {};
bool              g_loaded   = false;
bool              g_enabled  = false;
bool              g_upscales = false;
uint32_t          g_index    = 0; // Of the last frame begun.
std::mutex        g_mutex;        // For the functions that are not thread safe.
DlssgOptions      g_options {};   // As last set.
uint32_t          g_most   = 0;   // Generated frames per real one that the card can make.
uint32_t          g_faults = 0;   // Presents in a row that went wrong.
bool              g_failed = false;
Clock::time_point g_generated {}; // The last present with generated frames.

// Streamline keeps few tokens and gives the same one again only for its newest number, so the game's frames keep
// theirs here. Their numbers are above those that frames before the first controller read got.
constexpr uint32_t REFLEX_FRAMES = 1u << 24u;
struct ReflexToken {
	std::atomic<uint64_t>    frame {0};
	std::atomic<FrameToken*> token {nullptr};
};
std::array<ReflexToken, 4> g_reflex_tokens;

void Warn(std::string_view text) {
	Log::WriteToConsoleAndLog(fmt::format("WARNING: DLSS frame generation: {}.\n", text));
}

// Full video memory is no reason to stop: it passes, and what was given up here stayed off until the next start.
bool Done(int result) {
	if (result == OUT_OF_VIDEO_MEMORY) {
		static std::atomic<bool> told {false};
		if (!told.exchange(true, std::memory_order_relaxed)) {
			Log::WriteToConsoleAndLog("WARNING: Streamline: the video memory is full, DLSS goes on but may stutter.\n");
		}
		return true;
	}
	return result == OK;
}

void OnMessage(uint32_t type, const char* text) {
	static std::atomic<int> left {50}; // Some problems come back with every frame.
	if (type != 0 && text != nullptr && left.fetch_sub(1, std::memory_order_relaxed) > 0) {
		std::string_view line(text);
		while (line.ends_with('\n')) {
			line.remove_suffix(1);
		}
		Log::WriteToConsoleAndLog(fmt::format("Streamline: {}\n", line));
	}
}

// --streamline-folder, or the folder "streamline" next to the executable.
std::filesystem::path Folder() {
	if (const auto& configured = Config::GetStreamlineFolder(); !configured.empty()) {
		return configured;
	}
	const char* base = SDL_GetBasePath();
	return Common::PathFromUtf8(base != nullptr ? base : "") / "streamline";
}

std::vector<uint32_t> Features() {
	std::vector<uint32_t> features {DLSS_G, REFLEX, PCL};
	if (g_upscales) {
		features.push_back(DLSS);
	}
	return features;
}

// Of the first feature that cannot run.
int Supported(const AdapterInfo& adapter) {
	for (const auto feature: Features()) {
		if (const int result = g_api.is_feature_supported(feature, adapter); result != OK) {
			return result;
		}
	}
	return OK;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

// NVIDIA asks for this; Streamline checks its other files itself.
bool IsSigned(const std::filesystem::path& file) {
	const auto library = LoadLibraryExW(L"wintrust.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
	const auto verify  = reinterpret_cast<decltype(&WinVerifyTrust)>(
        library != nullptr ? GetProcAddress(library, "WinVerifyTrust") : nullptr);
	if (verify == nullptr) {
		return false;
	}
	WINTRUST_FILE_INFO info {};
	info.cbStruct      = sizeof(info);
	info.pcwszFilePath = file.c_str();
	WINTRUST_DATA data {};
	data.cbStruct            = sizeof(data);
	data.dwUIChoice          = WTD_UI_NONE;
	data.fdwRevocationChecks = WTD_REVOKE_NONE;
	data.dwUnionChoice       = WTD_CHOICE_FILE;
	data.pFile               = &info;
	data.dwProvFlags         = WTD_CACHE_ONLY_URL_RETRIEVAL;
	GUID action              = WINTRUST_ACTION_GENERIC_VERIFY_V2;
	return verify(static_cast<HWND>(INVALID_HANDLE_VALUE), &action, &data) == ERROR_SUCCESS;
}

// Why it cannot run, or "".
std::string Start() {
	if (Config::VrEnabled()) {
		return "does not work with --vr";
	}
	if (Config::Ps5ProEnabled()) {
		return "needs the game's FSR3, which --trinity replaces";
	}
	std::error_code ec;
	const auto      folder  = std::filesystem::absolute(Folder(), ec);
	const auto      dlss    = std::filesystem::absolute(Dlss::Folder(), ec);
	const auto      library = folder / LIBRARY;
	g_upscales              = Config::Fsr3ToDlssEnabled();
	if (const auto missing = MissingFile(folder, dlss, g_upscales); !missing.empty()) {
		return missing;
	}
	if (!IsSigned(library)) {
		return fmt::format("{} has no valid signature", LIBRARY);
	}
	const auto module = LoadLibraryExW(library.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
	if (module == nullptr) {
		return fmt::format("{} does not load (error {})", LIBRARY, GetLastError());
	}
	const auto bind = [&](auto& function, const char* name) {
		function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(
		    GetProcAddress(module, name));
		return function != nullptr;
	};
	if (!bind(g_api.init, "slInit") || !bind(g_api.shutdown, "slShutdown") ||
	    !bind(g_api.is_feature_supported, "slIsFeatureSupported") ||
	    !bind(g_api.get_feature_function, "slGetFeatureFunction") ||
	    !bind(g_api.get_new_frame_token, "slGetNewFrameToken") ||
	    !bind(g_api.set_constants, "slSetConstants") || !bind(g_api.set_tags, "slSetTagForFrame") ||
	    !bind(g_api.evaluate_feature, "slEvaluateFeature")) {
		return fmt::format("{} is too old", LIBRARY);
	}
	const auto     features = Features();
	const wchar_t* paths[] {folder.c_str(), dlss.c_str()};
	Preferences    preferences;
	preferences.paths          = paths;
	preferences.path_count     = g_upscales ? 2 : 1;
	preferences.log            = OnMessage;
	preferences.features       = features.data();
	preferences.feature_count  = static_cast<uint32_t>(features.size());
	preferences.engine_version = "1.0";
	preferences.project_id     = Dlss::PROJECT_ID;
	if (const int result = g_api.init(preferences, SDK_VERSION); result != OK) {
		return Describe(result);
	}
	if (const int result = Supported({}); result != OK) {
		g_api.shutdown();
		return Describe(result);
	}
	return "";
}

PFN_vkGetInstanceProcAddr DriverFunctions() {
	return reinterpret_cast<PFN_vkGetInstanceProcAddr>(
	    GetProcAddress(GetModuleHandleW(L"vulkan-1.dll"), "vkGetInstanceProcAddr"));
}

#else

std::string Start() {
	return "needs Windows";
}

PFN_vkGetInstanceProcAddr DriverFunctions() {
	return nullptr;
}

#endif

std::string DescribeStatus(uint32_t status) {
	return (status & 1u) != 0   ? "the picture is too small"
	       : (status & 2u) != 0 ? "it does not see the marks around a present"
	       : (status & 4u) != 0 ? "it does not take this HDR format"
	                            : fmt::format("status {}", status);
}

Resource MakeResource(const Dlss::Resource& image) {
	Resource resource;
	resource.image  = image.image;
	resource.view   = image.view;
	resource.layout = VK_IMAGE_LAYOUT_GENERAL;
	resource.width  = image.width;
	resource.height = image.height;
	resource.format = static_cast<uint32_t>(image.format);
	resource.usage  = VK_IMAGE_USAGE_SAMPLED_BIT | (image.read_write ? VK_IMAGE_USAGE_STORAGE_BIT
	                                                                 : VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
	return resource;
}

void SetOptions(const DlssgOptions& options) {
	if (options.mode != g_options.mode || options.flags != g_options.flags ||
	    options.frames_to_generate != g_options.frames_to_generate) {
		if (const int result = g_api.dlssg_set_options(VIEWPORT, options); !Done(result)) {
			Warn(fmt::format("its options were refused, {}", Describe(result)));
			g_failed = true;
			return;
		}
		g_options = options;
	}
}

} // namespace

std::string MissingFile(const std::filesystem::path& folder,
                        const std::filesystem::path& dlss_folder, bool upscales) {
	const auto has = [](const std::filesystem::path& in, const char* name) {
		std::error_code ec;
		return std::filesystem::is_regular_file(in / name, ec);
	};
	for (const char* name: {LIBRARY, "sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll",
	                        "sl.pcl.dll", "nvngx_dlssg.dll"}) {
		if (!has(folder, name)) {
			return fmt::format("{} is missing in {}", name, Common::PathToString(folder));
		}
	}
	if (upscales && !has(folder, "sl.dlss.dll")) {
		return fmt::format("sl.dlss.dll, for DLSS beside it, is missing in {}",
		                   Common::PathToString(folder));
	}
	if (upscales && !has(folder, "nvngx_dlss.dll") && !has(dlss_folder, "nvngx_dlss.dll")) {
		return fmt::format("nvngx_dlss.dll is missing in {}", Common::PathToString(dlss_folder));
	}
	return "";
}

std::string Describe(int result) {
	switch (result) {
		case DRIVER_TOO_OLD: return "the NVIDIA driver is too old";
		case WINDOWS_TOO_OLD: return "this version of Windows is too old";
		case GPU_SCHEDULING_OFF:
			return "\"Hardware-accelerated GPU scheduling\" is off in the graphics settings of Windows";
		case NO_SUPPORTED_ADAPTER:
		case ADAPTER_NOT_SUPPORTED: return "the card is no GeForce RTX 40 or 50";
		default: return fmt::format("Streamline error {}", result);
	}
}

Constants MakeConstants(const FrameGeneration::Inputs& inputs) {
	const auto& camera = inputs.camera;
	const float width  = static_cast<float>(inputs.width);
	const float height = static_cast<float>(inputs.height);
	const float y      = 1.0f / std::tan(camera.vertical_fov / 2.0f);
	const float x      = y * height / width;
	// Inverted depth is a + b / z.
	const float a = camera.far_plane > 0.0f
	                    ? -camera.near_plane / (camera.far_plane - camera.near_plane)
	                    : 0.0f;
	const float b = camera.near_plane * (1.0f - a);
	Constants   constants;
	constants.view_to_clip = {{{x, 0, 0, 0}, {0, y, 0, 0}, {0, 0, a, 1}, {0, 0, b, 0}}};
	constants.clip_to_view = {
	    {{1 / x, 0, 0, 0}, {0, 1 / y, 0, 0}, {0, 0, 0, 1 / b}, {0, 0, 1, -a / b}}};
	// shortcut: FSR3 is not told where the camera is, so position, axes and the matrices from frame to frame are
	// those of one that stands still. The motion vectors hold its motion, which the flag says. Read the game's
	// matrices if generated frames are seen to be wrong while the camera moves.
	for (int i = 0; i < 2; ++i) {
		constants.jitter[i] = inputs.jitter[i];
	}
	constants.motion_scale[0] = inputs.motion_scale[0] / width;
	constants.motion_scale[1] = inputs.motion_scale[1] / height;
	constants.near_plane      = camera.near_plane;
	constants.far_plane       = camera.far_plane > 0.0f ? camera.far_plane : camera.near_plane * 1e7f;
	constants.vertical_fov    = camera.vertical_fov;
	constants.aspect_ratio    = width / height;
	constants.reset           = inputs.cut ? Boolean::True : Boolean::False;
	return constants;
}

void Load() {
	if (!Config::DlssFrameGenerationEnabled()) {
		return;
	}
	auto reason = Start();
	std::error_code ec;
	if (const auto library = std::filesystem::absolute(Folder(), ec) / LIBRARY;
	    reason.empty() && !SDL_Vulkan_LoadLibrary(Common::PathToString(library).c_str())) {
		reason = SDL_GetError();
		g_api.shutdown();
	}
	g_loaded = reason.empty();
	if (!g_loaded) {
		Warn(fmt::format("{}; AMD's is used", reason));
	}
}

void CheckCard(vk::Instance instance, vk::PhysicalDevice card) {
	if (!g_loaded) {
		return;
	}
	vk::PhysicalDeviceIDProperties id;
	vk::PhysicalDeviceProperties2  properties {.pNext = &id};
	card.getProperties2(&properties);
	// Streamline skips the check of the card itself when it is given only the Vulkan handle.
	AdapterInfo adapter;
	adapter.luid      = id.deviceLUID.data();
	adapter.luid_size = VK_LUID_SIZE;
	if (const int result = id.deviceLUIDValid ? Supported(adapter) : ADAPTER_NOT_SUPPORTED;
	    result != OK) {
		Leave(Describe(result), instance, nullptr);
	}
}

bool Attach(vk::Instance instance, vk::Device device) {
	if (!g_loaded) {
		return false;
	}
	int        result = OK;
	const auto bind   = [&](auto& function, uint32_t feature, const char* name) {
		void* found = nullptr;
		if (result == OK) {
			result = g_api.get_feature_function(feature, name, found);
		}
		function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(found);
		return function != nullptr;
	};
	bool all = bind(g_api.dlssg_set_options, DLSS_G, "slDLSSGSetOptions") &&
	           bind(g_api.dlssg_get_state, DLSS_G, "slDLSSGGetState") &&
	           bind(g_api.reflex_set_options, REFLEX, "slReflexSetOptions") &&
	           bind(g_api.reflex_sleep, REFLEX, "slReflexSleep") &&
	           bind(g_api.pcl_set_marker, PCL, "slPCLSetMarker") &&
	           (!g_upscales || (bind(g_api.dlss_get_optimal_settings, DLSS, "slDLSSGetOptimalSettings") &&
	                            bind(g_api.dlss_set_options, DLSS, "slDLSSSetOptions")));
	if (all) {
		// DLSS frame generation refuses to run without this mode. Its other half, holding back the start of the
		// game's frames, comes only with display.reflex, see BeginFrame.
		result = g_api.reflex_set_options({});
		all    = result == OK;
	}
	if (!all) {
		Leave(fmt::format("it did not start on this card, {}", Describe(result)), instance, device);
		return false;
	}
	g_enabled = true;
	Log::WriteToConsoleAndLog(fmt::format("Frame generation: NVIDIA DLSS, up to {}x{}\n",
	                                      Config::GetFrameGenerationMultiplier(),
	                                      g_upscales ? ", with DLSS super resolution" : ""));
	return true;
}

void Leave(const std::string& reason, vk::Instance instance, vk::Device device) {
	Warn(fmt::format("{}; AMD's is used", reason));
	g_loaded = g_enabled = false;
	g_api.shutdown();
	auto& dispatcher = VULKAN_HPP_DEFAULT_DISPATCHER;
	dispatcher.init(DriverFunctions());
	dispatcher.init(instance);
	if (device) {
		dispatcher.init(device);
	}
}

void Shutdown() {
	if (g_loaded) {
		g_loaded = g_enabled = false;
		g_api.shutdown();
	}
}

int Check() {
	const auto reason = Start();
	if (reason.empty()) {
		g_api.shutdown();
	}
	Log::WriteToConsoleAndLog(
	    fmt::format("DLSS frame generation {}{}\n", reason.empty() ? "can run here" : "cannot run here: ", reason));
	return reason.empty() ? 0 : 1;
}

bool Loaded() {
	return g_loaded;
}

bool Enabled() {
	return g_enabled;
}

bool Upscales() {
	return g_enabled && g_upscales;
}

void SetReflex(bool boost) {
	const std::scoped_lock lock(g_mutex);
	ReflexOptions          options;
	options.mode = boost ? 2 : 1;
	if (const int result = g_api.reflex_set_options(options); result != OK) {
		Warn(fmt::format("NVIDIA Reflex was refused, {}", Describe(result)));
	}
}

void BeginFrame(uint64_t frame, bool may_wait) {
	if (!g_enabled) {
		return;
	}
	const auto  index = REFLEX_FRAMES + static_cast<uint32_t>(frame);
	FrameToken* token = nullptr;
	if (g_api.get_new_frame_token(token, &index) != OK || token == nullptr) {
		return;
	}
	auto& kept = g_reflex_tokens[frame % g_reflex_tokens.size()];
	kept.frame = 0;
	kept.token = token;
	kept.frame = frame;
	if (may_wait) {
		(void)g_api.reflex_sleep(*token); // Without g_mutex, which the present needs meanwhile.
	}
}

void Note(Marker marker, uint64_t frame) {
	if (const auto* token = TokenOf(frame); token != nullptr) {
		(void)g_api.pcl_set_marker(marker, *token);
	}
}

const FrameToken* TokenOf(uint64_t frame) {
	const auto& kept  = g_reflex_tokens[frame % g_reflex_tokens.size()];
	const auto* token = kept.token.load();
	return g_enabled && frame != 0 && kept.frame == frame ? token : nullptr;
}

Frame Begin(const FrameGeneration::Inputs& inputs) {
	auto* token = const_cast<FrameToken*>(TokenOf(Common::FrameLatency::ListFrame()));
	if (token == nullptr) {
		++g_index;
		if (g_api.get_new_frame_token(token, &g_index) != OK) {
			return {};
		}
	}
	if (token == nullptr || g_api.set_constants(MakeConstants(inputs), *token, VIEWPORT) != OK) {
		return {};
	}
	return {token, false};
}

bool Tag(vk::CommandBuffer command, const Frame& frame, uint32_t buffer, const Dlss::Resource& image,
         uint32_t width, uint32_t height) {
	const auto  resource = MakeResource(image);
	ResourceTag tag;
	tag.resource = &resource;
	tag.buffer   = buffer;
	tag.extent   = {0, 0, width, height};
	return g_api.set_tags(*frame.token, VIEWPORT, &tag, 1, static_cast<VkCommandBuffer>(command)) == OK;
}

std::optional<Dlss::Creation> Choose(const Pssr::Request& request, const Dlss::Inputs& inputs) {
	const std::scoped_lock lock(g_mutex);
	return Dlss::ChooseMode(request, inputs, [&](int mode) -> std::optional<Dlss::ModeSizes> {
		DlssOptions options;
		options.mode          = static_cast<uint32_t>(mode) + 1;
		options.output_width  = inputs.output.width;
		options.output_height = inputs.output.height;
		DlssOptimalSettings settings;
		if (g_api.dlss_get_optimal_settings(options, settings) != OK) {
			return std::nullopt;
		}
		return Dlss::ModeSizes {settings.width,      settings.height,    settings.min_width,
		                        settings.min_height, settings.max_width, settings.max_height};
	});
}

bool Upscale(vk::CommandBuffer command, const Frame& frame, const Dlss::Creation& creation,
             const Pssr::Request& request, const Dlss::Inputs& inputs) {
	if (frame.token == nullptr) {
		return false;
	}
	DlssOptions options;
	options.mode          = static_cast<uint32_t>(creation.mode) + 1;
	options.output_width  = creation.output_width;
	options.output_height = creation.output_height;
	options.pre_exposure  = request.pre_exposure;
	options.auto_exposure = (creation.flags & Pssr::kAutoExposure) != 0 ? Boolean::True : Boolean::False;
	std::ranges::fill(options.presets, Config::GetDlssPreset());

	std::array<Resource, 5>    resources;
	std::array<ResourceTag, 5> tags;
	std::array<const Base*, 6> chain {&VIEWPORT.base};
	uint32_t                   count = 0;
	const auto add = [&](uint32_t buffer, const Dlss::Resource& image, const Extent& extent) {
		resources[count]      = MakeResource(image);
		tags[count].resource  = &resources[count];
		tags[count].buffer    = buffer;
		tags[count].lifecycle = Lifecycle::ValidUntilEvaluate;
		tags[count].extent    = extent;
		chain[count + 1]      = &tags[count].base;
		count++;
	};
	const Extent rendered {request.y, request.x, request.width, request.height};
	add(SCALING_INPUT, inputs.color, rendered);
	add(DEPTH, inputs.depth, rendered);
	add(MOTION_VECTORS, inputs.motion, rendered);
	add(SCALING_OUTPUT, inputs.output, {0, 0, inputs.output.width, inputs.output.height});
	if (inputs.exposure != nullptr) {
		add(EXPOSURE, *inputs.exposure, {0, 0, inputs.exposure->width, inputs.exposure->height});
	}
	const std::scoped_lock lock(g_mutex);
	int                    result = g_api.dlss_set_options(VIEWPORT, options);
	if (Done(result)) {
		result = g_api.evaluate_feature(DLSS, *frame.token, chain.data(), count + 1,
		                                static_cast<VkCommandBuffer>(command));
	}
	if (!Done(result)) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "WARNING: DLSS: evaluation through Streamline failed ({}); the game's FSR3 runs.\n", result));
		return false;
	}
	return true;
}

void BeforePresent(const Frame& frame) {
	const std::scoped_lock lock(g_mutex);
	if (g_most == 0) {
		DlssgState state;
		if (Done(g_api.dlssg_get_state(VIEWPORT, state, nullptr)) && state.most_to_generate != 0) {
			g_most = state.most_to_generate;
			if (g_most + 1 < Config::GetFrameGenerationMultiplier()) {
				Warn(fmt::format("this card makes at most {}x", g_most + 1));
			}
		}
	}
	DlssgOptions options;
	options.mode               = frame.whole && !g_failed ? 1 : 0;
	options.frames_to_generate = std::min(Config::GetFrameGenerationMultiplier() - 1, std::max(g_most, 1u));
	SetOptions(options);
	if (g_options.mode != 0) {
		g_generated = Clock::now();
	}
	if (frame.token != nullptr) {
		(void)g_api.pcl_set_marker(Marker::PresentStart, *frame.token);
	}
}

uint32_t AfterPresent(const Frame& frame) {
	const std::scoped_lock lock(g_mutex);
	if (frame.token != nullptr) {
		(void)g_api.pcl_set_marker(Marker::PresentEnd, *frame.token);
	}
	DlssgState state;
	if (!Done(g_api.dlssg_get_state(VIEWPORT, state, nullptr)) || g_options.mode == 0) {
		return 0;
	}
	// The first frames after a start may lack something; what stays wrong is shown under a pink veil.
	g_faults = state.status != 0 ? g_faults + 1 : 0;
	if (g_faults == 30) {
		Warn(fmt::format("{}; only real frames are shown", DescribeStatus(state.status)));
		g_failed = true;
	}
	return state.presented > 1 ? state.presented - 1 : 0;
}

bool Generating() {
	const std::scoped_lock lock(g_mutex);
	return g_enabled && g_options.mode != 0 && Clock::now() - g_generated < MAX_GENERATION_GAP;
}

void StopGenerating() {
	if (g_enabled) {
		const std::scoped_lock lock(g_mutex);
		DlssgOptions           options;
		options.flags = 0;
		SetOptions(options);
	}
}

void Use(const Functions& functions, bool upscales) {
	g_api      = functions;
	g_loaded   = true;
	g_enabled  = true;
	g_upscales = upscales;
	g_index    = 0;
	for (auto& kept: g_reflex_tokens) kept.frame = 0;
	g_options  = {};
	g_most     = 0;
	g_faults   = 0;
	g_failed   = false;
}

} // namespace Libs::Graphics::Streamline
