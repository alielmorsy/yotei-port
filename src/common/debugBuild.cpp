#include "common/debugBuild.h"

#ifdef KYTY_DEBUG_VALID_BUILD

#include "common/common.h"
#include "common/logging/log.h"

#include <chrono>
#include <fmt/format.h>
#include <string>
#include <string_view>
#include <thread>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#endif

namespace Common::DebugBuild {

std::atomic<ExitCallback> g_before_exit {nullptr};

void BeforeExit() {
	if (const auto callback = g_before_exit.load(std::memory_order_acquire); callback != nullptr) {
		callback();
	}
	// Several threads fail at once when the device is lost. The first one closes the log and ends the
	// process; another one must not end it in the middle of that. Not forever, should the first one hang.
	static std::atomic_flag ending;
	if (ending.test_and_set()) {
		std::this_thread::sleep_for(std::chrono::seconds(20));
	}
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

// Unlike Utf16ToUtf8 it does not throw at half a character.
static std::string Utf8(std::wstring_view wide) {
	const auto  length = static_cast<int>(wide.size());
	std::string text(
	    static_cast<size_t>(WideCharToMultiByte(CP_UTF8, 0, wide.data(), length, nullptr, 0, nullptr, nullptr)), '\0');
	WideCharToMultiByte(CP_UTF8, 0, wide.data(), length, text.data(), static_cast<int>(text.size()), nullptr, nullptr);
	return text;
}

static std::wstring Variable(const wchar_t* name) {
	std::wstring value(GetEnvironmentVariableW(name, nullptr, 0), L'\0');
	if (!value.empty()) {
		value.resize(GetEnvironmentVariableW(name, value.data(), static_cast<DWORD>(value.size())));
	}
	return value;
}

void UseShippedLayers(bool replace) {
	std::wstring program(32768, L'\0');
	program.resize(GetModuleFileNameW(nullptr, program.data(), static_cast<DWORD>(program.size())));
	const auto folder = program.substr(0, program.find_last_of(L"\\/")) + L"\\vulkan_layers";
	const auto exists = [&](const wchar_t* file) {
		return GetFileAttributesW((folder + file).c_str()) != INVALID_FILE_ATTRIBUTES;
	};
	const bool manifest = exists(L"\\VkLayer_khronos_validation.json");
	const bool library  = exists(L"\\VkLayer_khronos_validation.dll");
	Log::Write({}, fmt::format("Debug layers: vulkan_layers next to the program has the manifest: {}, the "
	                           "library: {}; set for the loader with {}\n",
	                           manifest, library, replace ? "VK_LAYER_PATH" : "VK_ADD_LAYER_PATH"));
	if (!manifest || !library) {
		return;
	}
	// The loader reads the variables of the process, not those of the C runtime.
	const auto* name = replace ? L"VK_LAYER_PATH" : L"VK_ADD_LAYER_PATH";
	const auto  old  = Variable(name);
	if (old.find(folder) == std::wstring::npos) { // A game that starts itself anew inherits it.
		SetEnvironmentVariableW(name, (old.empty() ? folder : folder + L";" + old).c_str());
	}
}

bool IsElevated() {
	HANDLE token = nullptr;
	if (OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token) == 0) {
		return false;
	}
	TOKEN_ELEVATION elevation {};
	DWORD           size = 0;
	const bool      read = GetTokenInformation(token, TokenElevation, &elevation, sizeof(elevation), &size) != 0;
	CloseHandle(token);
	return read && elevation.TokenIsElevated != 0;
}

static std::string RegistryNumber(const wchar_t* key, const wchar_t* name) {
	DWORD value = 0;
	DWORD size  = sizeof(value);
	return RegGetValueW(HKEY_LOCAL_MACHINE, key, name, RRF_RT_REG_DWORD, nullptr, &value, &size) == ERROR_SUCCESS
	           ? std::to_string(value)
	           : "not set";
}

static void LogWindows() {
	OSVERSIONINFOW version {};
	version.dwOSVersionInfoSize = sizeof(version);
	// GetVersionEx tells programs without a manifest an old version.
	using RtlGetVersionFunction = LONG(WINAPI*)(OSVERSIONINFOW*);
	if (const auto ntdll = GetModuleHandleW(L"ntdll.dll"); ntdll != nullptr) {
		if (const auto get = reinterpret_cast<RtlGetVersionFunction>(
		        reinterpret_cast<void*>(GetProcAddress(ntdll, "RtlGetVersion")));
		    get != nullptr) {
			get(&version);
		}
	}
	SYSTEMTIME now {};
	GetLocalTime(&now);
	constexpr const wchar_t* Graphics = L"SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers";
	Log::Write({}, fmt::format("Debug start: {:04}-{:02}-{:02} {:02}:{:02}:{:02} local time, Windows {}.{}.{}.{}, "
	                           "administrator: {}\n"
	                           "Debug Windows graphics: HwSchMode {} (2: the card schedules), TdrLevel {}, "
	                           "TdrDelay {}, TdrDdiDelay {}\n",
	                           now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond,
	                           version.dwMajorVersion, version.dwMinorVersion, version.dwBuildNumber,
	                           RegistryNumber(L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", L"UBR"),
	                           IsElevated(), RegistryNumber(Graphics, L"HwSchMode"),
	                           RegistryNumber(Graphics, L"TdrLevel"), RegistryNumber(Graphics, L"TdrDelay"),
	                           RegistryNumber(Graphics, L"TdrDdiDelay")));
}

void LogSystemMemory(const char* prefix) {
	MEMORYSTATUSEX status {};
	status.dwLength = sizeof(status);
	if (GlobalMemoryStatusEx(&status) != 0) {
		Log::Write({}, fmt::format("{}system memory: {} MB of {} MB free, commit: {} MB of {} MB free\n", prefix,
		                           status.ullAvailPhys >> 20u, status.ullTotalPhys >> 20u,
		                           status.ullAvailPageFile >> 20u, status.ullTotalPageFile >> 20u));
	}
}

static void LogVariables() {
	wchar_t* const all = GetEnvironmentStringsW();
	if (all == nullptr) {
		return;
	}
	std::string text = "Debug variables:";
	for (const wchar_t* next = all; *next != L'\0'; next += std::wstring_view(next).size() + 1) {
		const std::wstring_view entry(next);
		if (!entry.starts_with(L"KYTY_") && !entry.starts_with(L"VK_")) {
			continue;
		}
		const auto split = entry.find(L'=');
		if (split == std::wstring_view::npos) {
			continue;
		}
		// A path can hold the user's name.
		const bool path = entry.find_first_of(L"\\/:", split) != std::wstring_view::npos;
		text += " " + Utf8(entry.substr(0, split + 1)) + (path ? "<path>" : Utf8(entry.substr(split + 1)));
	}
	FreeEnvironmentStringsW(all);
	Log::Write({}, text + "\n");
}

#else

// shortcut: only the Windows package ships the layer, elsewhere the installed one is used.
void UseShippedLayers(bool /*replace*/) {}
bool IsElevated() {
	return false;
}
static void LogWindows() {}
void        LogSystemMemory(const char* /*prefix*/) {}
static void LogVariables() {}

#endif

void LogStart(const Config::ConfigOptions& options) {
	LogWindows();
	LogSystemMemory("Debug ");
	LogVariables();

	std::string text = "Debug settings, as passed (this build turns the log file and Vulkan validation on whatever "
	                   "they say):";
	const auto  show = [&](const char* name, const auto& value) { text += fmt::format(" {}={}", name, value); };
#define KYTY_SHOW(field) show(#field, options.field)
#define KYTY_SHOW_ENUM(field) show(#field, static_cast<int>(options.field))
#define KYTY_SHOW_GIVEN(field) show(#field, options.field.empty() ? "none" : "given")
	KYTY_SHOW(screen_width);
	KYTY_SHOW(screen_height);
	KYTY_SHOW_ENUM(present_mode);
	KYTY_SHOW(gpu_index);
	KYTY_SHOW(fullscreen_enabled);
	KYTY_SHOW(hdr_enabled);
	KYTY_SHOW(stretch_enabled);
	KYTY_SHOW(splash_enabled);
	KYTY_SHOW(vr_enabled);
	KYTY_SHOW(pro_enabled);
	KYTY_SHOW_ENUM(pssr_upscaler);
	KYTY_SHOW_GIVEN(dlss_folder);
	KYTY_SHOW(dlss_preset);
	KYTY_SHOW_GIVEN(fsr_folder);
	KYTY_SHOW(fsr3_to_dlss);
	KYTY_SHOW(frame_generation);
	KYTY_SHOW(frame_generation_max);
	KYTY_SHOW_ENUM(frame_generation_method);
	KYTY_SHOW(frame_generation_multiplier);
	KYTY_SHOW_GIVEN(streamline_folder);
	KYTY_SHOW(skip_texture_levels);
	KYTY_SHOW(amd_cpu_enabled);
	KYTY_SHOW(guest_tsc_enabled);
	KYTY_SHOW(network_connected);
	KYTY_SHOW(psn_emulation_enabled);
	KYTY_SHOW(vblank_frequency);
	KYTY_SHOW(flips_when_ready);
	KYTY_SHOW(vulkan_validation_enabled);
	KYTY_SHOW(gpu_assisted_validation_enabled);
	KYTY_SHOW(shader_validation_enabled);
	KYTY_SHOW(shader_cache_enabled);
	KYTY_SHOW(shader_list_enabled);
	KYTY_SHOW(background_shaders_enabled);
	KYTY_SHOW(pipelines_on_demand);
	KYTY_SHOW(pause_on_compile_enabled);
	KYTY_SHOW(auto_pause_on_compile);
	KYTY_SHOW(command_buffer_dump_enabled);
	KYTY_SHOW(graphics_debug_dump_enabled);
	KYTY_SHOW_ENUM(printf_direction);
	KYTY_SHOW(profiler_enabled);
	KYTY_SHOW(spirv_debug_printf_enabled);
	KYTY_SHOW(renderdoc_enabled);
	KYTY_SHOW(readback_linear_images);
	KYTY_SHOW(readback_tiled_images);
	KYTY_SHOW(readback_storage_images);
	KYTY_SHOW(sync_raw_image_buffers);
	KYTY_SHOW(flush_draws);
	KYTY_SHOW(tessellation_enabled);
	KYTY_SHOW(occlusion_queries_enabled);
	KYTY_SHOW(relaxed_shader_float);
	KYTY_SHOW(halves_in_turn);
	KYTY_SHOW(native_rt);
	KYTY_SHOW(lod_stats_enabled);
	KYTY_SHOW(perf_overlay_enabled);
	KYTY_SHOW(playgo_hack_enabled);
	KYTY_SHOW(skip_notice_screen);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	KYTY_SHOW(red_zone_protection_enabled);
#endif
#undef KYTY_SHOW
#undef KYTY_SHOW_ENUM
#undef KYTY_SHOW_GIVEN
	Log::Write({}, text + "\n");
}

} // namespace Common::DebugBuild

#endif
