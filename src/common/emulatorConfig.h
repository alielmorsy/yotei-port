#ifndef KYTY_COMMON_EMULATOR_CONFIG_H_
#define KYTY_COMMON_EMULATOR_CONFIG_H_

#include "common/common.h"
#include "graphics/gpu_v2/public/config.h"

#include <cstddef>
#include <cstdlib>
#include <array>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Config {

void Initialize();
void Shutdown();

struct Lifecycle {
	static constexpr const char* name       = "Config";
	static constexpr auto        initialize = Config::Initialize;
	static constexpr auto        shutdown   = Config::Shutdown;
};

enum class LogDirection { Silent, Console, File };

enum class PresentMode { Fifo, Mailbox, Immediate };

enum class PssrUpscaler { Linear, DLSS, FSR };

enum class FrameGenerationMethod { FSR, DLSS };

enum class ReflexMode { Off, On, Boost };

// Values are the speaker types games read.
enum class AudioOutput { TV, AVReceiver, SoundBar, Headphones };

using Keymap = std::vector<std::string>;
using ControllerColor = std::array<uint8_t, 3>;

constexpr uint32_t DEFAULT_CONSOLE_LANGUAGE = 1;
constexpr uint32_t MAX_CONSOLE_LANGUAGE     = 30;
constexpr std::size_t MAX_USER_NAME_LENGTH = 16;
constexpr int32_t DEFAULT_USER_ID           = 1000;

constexpr int     MAX_PLAYERS         = 4;
constexpr int32_t PLAYER_USER_ID_STEP = 0x100;
constexpr int32_t MAX_USER_ID =
    std::numeric_limits<int32_t>::max() - (MAX_PLAYERS - 1) * PLAYER_USER_ID_STEP;

constexpr bool IsConfiguredUserIdValid(int32_t user_id) {
	constexpr int32_t USER_ID_EVERYONE = 0xfe;
	constexpr int32_t USER_ID_SYSTEM   = 0xff;
	return user_id >= 0 && user_id <= MAX_USER_ID && user_id != USER_ID_EVERYONE &&
	       user_id != USER_ID_SYSTEM;
}

// KYTY_BACKGROUND_SHADERS=0 turns them off, which config.json sets as well.
inline bool BackgroundShadersByDefault() {
	const char* env = std::getenv("KYTY_BACKGROUND_SHADERS");
	return env == nullptr || std::string_view(env) != "0";
}

// The same for KYTY_PIPELINES_ON_DEMAND.
inline bool PipelinesOnDemandByDefault() {
	const char* env = std::getenv("KYTY_PIPELINES_ON_DEMAND");
	return env == nullptr || std::string_view(env) != "0";
}

struct ConfigOptions {
	uint32_t               screen_width                = 1280;
	uint32_t               screen_height               = 720;
	std::string            user_name                   = "Kyty";
	int32_t                user_id                     = DEFAULT_USER_ID;
	std::string            audio_input_device;
	AudioOutput            audio_output                = AudioOutput::TV;
	bool                   audio_3d_enabled            = false;
	std::optional<ControllerColor> controller_color;
	uint32_t               controller_speaker_volume      = 50;
	uint32_t               controller_vibration_intensity = 100;
	// 0 shares player 1 with the first gamepad; 1..MAX_PLAYERS dedicates that player to the keyboard.
	uint32_t               keyboard_player                = 0;
	PresentMode            present_mode                = PresentMode::Mailbox;
	int32_t                gpu_index                   = -1;
	bool                   fullscreen_enabled          = true;
	bool                   hdr_enabled                 = false;
	bool                   hide_cursor_enabled         = false;
	bool                   auto_ultrawide_enabled      = true;
	bool                   stretch_enabled             = false;
	bool                   splash_enabled              = false;
	bool                   vr_enabled                  = false;
	bool                   pro_enabled                 = false;
	PssrUpscaler           pssr_upscaler               = PssrUpscaler::Linear;
	std::filesystem::path  dlss_folder;
	uint32_t               dlss_preset                 = 0; // 0 is the model default
	std::filesystem::path  fsr_folder;
	bool                   fsr3_to_dlss                = false;
	bool                   frame_generation            = false;
	uint32_t               frame_generation_max        = 20; // Percent of the real frames, with FSR.
	FrameGenerationMethod  frame_generation_method     = FrameGenerationMethod::FSR;
	uint32_t               frame_generation_multiplier = 2; // With DLSS.
	std::filesystem::path  streamline_folder;
	uint32_t               skip_texture_levels         = 1; // Of large compressed textures.
	bool                   amd_cpu_enabled             = false;
	bool                   guest_tsc_enabled           = false;
	bool                   network_connected           = false;
	bool                   psn_emulation_enabled       = false;
	uint32_t               vblank_frequency            = 60;
	bool                   flips_when_ready            = false; // Late ones do not wait for a vblank.
	ReflexMode             reflex                      = ReflexMode::Off; // NVIDIA's; see frameLatency.h.
	uint32_t               console_language            = DEFAULT_CONSOLE_LANGUAGE;
	bool                   vulkan_validation_enabled   = false;
	bool                   shader_validation_enabled   = false;
	bool                   shader_cache_enabled        = false;
	bool                   shader_list_enabled         = false;
	// Shader lists of other players in _PipelineCache: how long a start may build shaders from them, 0 for
	// never, and whether the rest is built while the game runs, which also needs the next option.
	uint32_t               other_shader_lists_seconds    = 60;
	bool                   other_shader_lists_background = true;
	bool                   background_shaders_enabled  = BackgroundShadersByDefault();
	bool                   pipelines_on_demand         = PipelinesOnDemandByDefault();
	bool                   pause_on_compile_enabled    = false;
	bool                   auto_pause_on_compile       = false;
	LogDirection           shader_log_direction        = LogDirection::Silent;
	std::filesystem::path  shader_log_folder           = "_Shaders";
	bool                   command_buffer_dump_enabled = false;
	std::filesystem::path  command_buffer_dump_folder  = "_Buffers";
	bool                   graphics_debug_dump_enabled = false;
	LogDirection           printf_direction            = LogDirection::Silent;
	std::filesystem::path  printf_output_file          = "_kyty.txt";
	bool                   profiler_enabled            = false;
	bool                   spirv_debug_printf_enabled  = false;
	bool                   gpu_assisted_validation_enabled = false;
	bool                   renderdoc_enabled           = false;
	bool                   readback_linear_images      = false;
	bool                   readback_tiled_images       = false;
	bool                   readback_storage_images     = false;
	bool                   sync_raw_image_buffers      = false;
	uint32_t               flush_draws                 = 0; // 0 is off
	bool                   tessellation_enabled        = false;
	bool                   occlusion_queries_enabled   = false;
	bool                   relaxed_shader_float        = false;
	bool                   halves_in_turn              = true;
	bool                   native_rt                   = false;
	bool                   lod_stats_enabled           = false;
	bool                   trophy_enabled              = true;
	uint32_t               trophy_duration_seconds     = 6;
	bool                   perf_overlay_enabled            = false;
	bool                   playgo_hack_enabled         = false;
	bool                   skip_notice_screen          = true;
	std::string            launch_activity;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	bool red_zone_protection_enabled = false;
#endif
	Kyty::GpuV2::GpuV2Config gpu_backend; // Only for KYTY_GPU_BACKEND=V2.
	Keymap keymap;
	// Ordinary boots need a non-null argv[0]; --guest-exec supplies the caller's arguments.
	std::vector<std::string> guest_arguments {""};
};

void Load(const ConfigOptions& cfg);

uint32_t GetScreenWidth();
uint32_t GetScreenHeight();
const std::string& GetUserName();
int32_t  GetUserId();
const std::string& GetAudioInputDevice();
AudioOutput GetAudioOutput();
bool Audio3dEnabled();
const std::optional<ControllerColor>& GetControllerColor();
uint32_t GetControllerSpeakerVolume();
uint32_t GetControllerVibrationIntensity();
uint32_t GetKeyboardPlayer();
// Player 0 is the configured user; later players derive their IDs from it.
int32_t  GetPlayerUserId(int player);
// Returns -1 when the user ID does not belong to any player.
int      GetPlayerFromUserId(int32_t user_id);
// Players after the first are guests: they have no profile, trophies or NP account.
bool     IsGuestUserId(int32_t user_id);
PresentMode GetPresentMode();
int32_t GetGpuIndex();
bool     FullscreenEnabled();
bool     HdrEnabled();
bool     HideCursorEnabled();
bool     StretchEnabled();
bool     VrEnabled();
bool     Ps5ProEnabled();
PssrUpscaler GetPssrUpscaler();
const std::filesystem::path& GetDlssFolder();
uint32_t GetDlssPreset();
const std::filesystem::path& GetFsrFolder();
bool     Fsr3ToDlssEnabled();
bool     FrameGenerationEnabled();
uint32_t GetFrameGenerationMax();
bool     DlssFrameGenerationEnabled(); // Chosen, whether it can run or not; false before Initialize.
uint32_t GetFrameGenerationMultiplier();
const std::filesystem::path& GetStreamlineFolder();
uint32_t GetSkippedTextureLevels();
bool     DlssEnabled(); // for PSSR or FSR3; false before Initialize
bool     AmdCpuEnabled();
bool     GuestTscEnabled();
bool     IsNetworkConnected();
bool     PsnEmulationEnabled();
uint32_t GetVblankFrequency();
bool     FlipsWhenReadyEnabled();
ReflexMode GetReflexMode();
uint32_t GetConsoleLanguage();
bool     VulkanValidationEnabled();

bool                   ShaderValidationEnabled();
bool                   ShaderCacheEnabled();
bool                   ShaderListEnabled();
uint32_t               OtherShaderListsSeconds();
bool                   OtherShaderListsBackground();
bool                   BackgroundShadersEnabled();
bool                   PipelinesOnDemandEnabled();
bool                   PauseOnCompileEnabled();
bool                   AutoPauseOnCompileEnabled(); // Before PauseOnCompileEnabled.
LogDirection           GetShaderLogDirection();
std::filesystem::path  GetShaderLogFolder();

bool                  CommandBufferDumpEnabled();
std::filesystem::path GetCommandBufferDumpFolder();

bool GraphicsDebugDumpEnabled();

LogDirection          GetPrintfDirection();
std::filesystem::path GetPrintfOutputFile();

bool ProfilerEnabled();

bool SpirvDebugPrintfEnabled();

bool GpuAssistedValidationEnabled();

bool RenderDocEnabled();
bool ReadbackLinearImagesEnabled();
bool ReadbackTiledImagesEnabled();
bool ReadbackStorageImagesEnabled();
bool SyncRawImageBuffersEnabled();
uint32_t GetFlushDraws();
bool TessellationEnabled();
bool OcclusionQueriesEnabled();
bool RelaxedShaderFloatEnabled();
bool HalvesInTurnEnabled();
bool NativeRtEnabled();
bool LodStatsEnabled();
bool TrophyEnabled();
uint32_t GetTrophyDurationSeconds();
bool PlayGoHackEnabled();
bool SkipNoticeScreen();
// Activity ID of the one-shot launchActivity game intent; empty sends none.
const std::string& GetLaunchActivity();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
bool RedZoneProtectionEnabled();
#endif

// Its numbers are within their limits.
const Kyty::GpuV2::GpuV2Config& GetGpuBackendConfig();

const Keymap& GetKeymap();
const std::vector<std::string>& GetGuestArguments();

} // namespace Config

#endif /* KYTY_COMMON_EMULATOR_CONFIG_H_ */
