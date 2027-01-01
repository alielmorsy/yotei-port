#include "common/emulatorConfig.h"

#include "common/assert.h"
#include "common/debugCounters.h"

#include <algorithm>
#include <bit>
#include <memory>

namespace Config {

static std::unique_ptr<ConfigOptions> g_config;

void Initialize() {
	EXIT_IF(g_config != nullptr);

	g_config = std::make_unique<ConfigOptions>();
}

void Shutdown() {
	Common::DebugCounters::SetEnabled(false);
	g_config.reset();
}

static void ClampGpuBackend(Kyty::GpuV2::GpuV2Config& gpu) {
	gpu.device_block_mb   = std::clamp(gpu.device_block_mb, 4u, 64u);
	gpu.pipe_capacity_mb  = std::bit_ceil(std::clamp(gpu.pipe_capacity_mb, 1u, 1024u));
	gpu.pipe_spin_us      = std::min(gpu.pipe_spin_us, 10000u);
	gpu.image_heap_slots  = std::clamp(gpu.image_heap_slots, 64u, 65536u);
	gpu.vmem_protect_max_gap_pages = std::min(gpu.vmem_protect_max_gap_pages, 1024u);
	gpu.vmem_open_after_writes     = std::clamp(gpu.vmem_open_after_writes, 2u, 65536u);
	gpu.store_runs        = std::min(gpu.store_runs, 2u);
	gpu.store_sites       = std::min(gpu.store_sites, 3u);
	gpu.store_site_limit  = std::clamp(gpu.store_site_limit, 1u, 4096u);
	gpu.read_sites        = std::min(gpu.read_sites, 1u);
	gpu.buffer_reserve_percent = std::min(gpu.buffer_reserve_percent, 100u);
	gpu.buffer_growth          = std::min(gpu.buffer_growth, 1u);
	gpu.kept_textures_mb  = std::min(gpu.kept_textures_mb, 4096u);
	gpu.move_blocks       = std::min(gpu.move_blocks, 2u);
	gpu.old_target_frames = std::min(gpu.old_target_frames, 80u);
	gpu.draw_batch        = std::clamp(gpu.draw_batch, 1u, 8u);
	gpu.draw_worth_waking = std::clamp(gpu.draw_worth_waking, 1u, 16u);
	gpu.draw_priority     = std::min(gpu.draw_priority, 2u);
	gpu.texture_priority  = std::min(gpu.texture_priority, 100u);
	gpu.finish_buffers    = std::min(gpu.finish_buffers, 2u);
	gpu.runs_past_waits   = std::min(gpu.runs_past_waits, 2u);
	gpu.parallel_draws    = std::min(gpu.parallel_draws, 2u);
	gpu.repeat_dispatches = std::min(gpu.repeat_dispatches, 2u);
	gpu.upload_queue      = std::min(gpu.upload_queue, 2u);
	gpu.early_results     = std::min(gpu.early_results, 2u);
	gpu.processor_lists_first = std::min(gpu.processor_lists_first, 3u);
	gpu.fault_window_kb   = std::min(gpu.fault_window_kb, 256u);
}

void Load(const ConfigOptions& cfg) {
	EXIT_IF(g_config == nullptr);
	EXIT_IF(cfg.user_name.empty() || cfg.user_name.size() > MAX_USER_NAME_LENGTH);
	EXIT_IF(!IsConfiguredUserIdValid(cfg.user_id));
	EXIT_IF(cfg.controller_speaker_volume > 100 || cfg.controller_vibration_intensity > 100);
	EXIT_IF(cfg.keyboard_player > static_cast<uint32_t>(MAX_PLAYERS));

	*g_config = cfg;
	ClampGpuBackend(g_config->gpu_backend);
#ifdef KYTY_DEBUG_VALID_BUILD
	// Users start this build through a launcher that may pass "Silent".
	g_config->printf_direction = LogDirection::File;
	if (g_config->printf_output_file.empty()) {
		g_config->printf_output_file = ConfigOptions {}.printf_output_file;
	}
	g_config->vulkan_validation_enabled = true;
#endif
	Common::DebugCounters::SetEnabled(cfg.perf_overlay_enabled);
}

uint32_t GetScreenWidth() {
	return g_config->screen_width;
}

uint32_t GetScreenHeight() {
	return g_config->screen_height;
}

const std::string& GetUserName() {
	return g_config->user_name;
}

int32_t GetUserId() {
	return g_config->user_id;
}

const std::string& GetAudioInputDevice() {
	return g_config->audio_input_device;
}

AudioOutput GetAudioOutput() {
	return g_config->audio_output;
}

bool Audio3dEnabled() {
	return g_config->audio_3d_enabled;
}

const std::optional<ControllerColor>& GetControllerColor() {
	return g_config->controller_color;
}

uint32_t GetControllerSpeakerVolume() {
	return g_config->controller_speaker_volume;
}

uint32_t GetControllerVibrationIntensity() {
	return g_config->controller_vibration_intensity;
}

uint32_t GetKeyboardPlayer() {
	return g_config->keyboard_player;
}

int32_t GetPlayerUserId(int player) {
	return g_config->user_id + player * PLAYER_USER_ID_STEP;
}

int GetPlayerFromUserId(int32_t user_id) {
	for (int player = 0; player < MAX_PLAYERS; player++) {
		if (user_id == GetPlayerUserId(player)) {
			return player;
		}
	}
	return -1;
}

bool IsGuestUserId(int32_t user_id) {
	return GetPlayerFromUserId(user_id) > 0;
}

PresentMode GetPresentMode() {
	return g_config->present_mode;
}

int32_t GetGpuIndex() {
	return g_config->gpu_index;
}

bool FullscreenEnabled() {
	return g_config->fullscreen_enabled;
}

bool HdrEnabled() {
	return g_config->hdr_enabled;
}

bool HideCursorEnabled() {
	return g_config->hide_cursor_enabled;
}

bool StretchEnabled() {
	return g_config->stretch_enabled;
}

bool VrEnabled() {
	return g_config->vr_enabled;
}

bool Ps5ProEnabled() {
	return g_config->pro_enabled;
}

PssrUpscaler GetPssrUpscaler() {
	return g_config->pssr_upscaler;
}

const std::filesystem::path& GetDlssFolder() {
	return g_config->dlss_folder;
}

uint32_t GetDlssPreset() {
	return g_config->dlss_preset;
}

const std::filesystem::path& GetFsrFolder() {
	return g_config->fsr_folder;
}

uint32_t GetSkippedTextureLevels() {
	return g_config->skip_texture_levels;
}

bool Fsr3ToDlssEnabled() {
	return g_config->fsr3_to_dlss;
}

bool FrameGenerationEnabled() {
	return g_config->frame_generation;
}

uint32_t GetFrameGenerationMax() {
	return g_config->frame_generation_max;
}

bool DlssFrameGenerationEnabled() {
	return g_config != nullptr && g_config->frame_generation &&
	       g_config->frame_generation_method == FrameGenerationMethod::DLSS;
}

uint32_t GetFrameGenerationMultiplier() {
	return g_config->frame_generation_multiplier;
}

const std::filesystem::path& GetStreamlineFolder() {
	return g_config->streamline_folder;
}

bool DlssEnabled() {
	return g_config != nullptr &&
	       (g_config->fsr3_to_dlss ||
	        (g_config->pro_enabled && g_config->pssr_upscaler == PssrUpscaler::DLSS));
}

bool AmdCpuEnabled() {
	return g_config->amd_cpu_enabled;
}

bool GuestTscEnabled() {
	return g_config->guest_tsc_enabled;
}

bool FlipsWhenReadyEnabled() {
	return g_config->flips_when_ready;
}

ReflexMode GetReflexMode() {
	return g_config->reflex;
}

uint32_t GetVblankFrequency() {
	return std::clamp(g_config->vblank_frequency, 30u, 360u);
}

uint32_t GetConsoleLanguage() {
	return g_config->console_language;
}

bool VulkanValidationEnabled() {
	return g_config->vulkan_validation_enabled;
}

bool IsNetworkConnected() {
	return g_config->network_connected;
}

bool PsnEmulationEnabled() {
	return g_config->psn_emulation_enabled;
}

bool ShaderValidationEnabled() {
	return g_config->shader_validation_enabled;
}

bool ShaderCacheEnabled() {
	return g_config->shader_cache_enabled;
}

bool ShaderListEnabled() {
	return g_config->shader_list_enabled;
}

uint32_t OtherShaderListsSeconds() {
	return g_config->other_shader_lists_seconds;
}

bool OtherShaderListsBackground() {
	return g_config->other_shader_lists_background;
}

bool BackgroundShadersEnabled() {
	return g_config->background_shaders_enabled;
}

bool PipelinesOnDemandEnabled() {
	return g_config->pipelines_on_demand;
}

bool PauseOnCompileEnabled() {
	return g_config->pause_on_compile_enabled;
}

bool AutoPauseOnCompileEnabled() {
	return g_config->auto_pause_on_compile;
}

LogDirection GetShaderLogDirection() {
	return g_config->shader_log_direction;
}

std::filesystem::path GetShaderLogFolder() {
	return g_config->shader_log_folder;
}

bool CommandBufferDumpEnabled() {
	return g_config->command_buffer_dump_enabled;
}

std::filesystem::path GetCommandBufferDumpFolder() {
	return g_config->command_buffer_dump_folder;
}

bool GraphicsDebugDumpEnabled() {
	return g_config->graphics_debug_dump_enabled;
}

LogDirection GetPrintfDirection() {
	return g_config->printf_direction;
}

std::filesystem::path GetPrintfOutputFile() {
	return g_config->printf_output_file;
}

bool ProfilerEnabled() {
	return g_config->profiler_enabled;
}

bool SpirvDebugPrintfEnabled() {
	return g_config->spirv_debug_printf_enabled;
}

bool GpuAssistedValidationEnabled() {
	return g_config->gpu_assisted_validation_enabled && g_config->vulkan_validation_enabled;
}

bool RenderDocEnabled() {
	return g_config->renderdoc_enabled;
}

bool ReadbackLinearImagesEnabled() {
	return g_config->readback_linear_images;
}

bool ReadbackTiledImagesEnabled() {
	return g_config->readback_tiled_images;
}

bool ReadbackStorageImagesEnabled() {
	return g_config->readback_storage_images;
}

bool SyncRawImageBuffersEnabled() {
	return g_config->sync_raw_image_buffers;
}

uint32_t GetFlushDraws() {
	return g_config->flush_draws;
}

bool TessellationEnabled() {
	return g_config->tessellation_enabled;
}

bool OcclusionQueriesEnabled() {
	return g_config->occlusion_queries_enabled;
}

bool RelaxedShaderFloatEnabled() {
	return g_config->relaxed_shader_float;
}

bool HalvesInTurnEnabled() {
	return g_config->halves_in_turn;
}

bool NativeRtEnabled() {
	return g_config->native_rt;
}

bool LodStatsEnabled() {
	return g_config->lod_stats_enabled;
}

bool TrophyEnabled() {
	return g_config->trophy_enabled;
}

uint32_t GetTrophyDurationSeconds() {
	return std::clamp(g_config->trophy_duration_seconds, 5u, 10u);
}

bool PlayGoHackEnabled() {
	return g_config->playgo_hack_enabled;
}

bool SkipNoticeScreen() {
	return g_config->skip_notice_screen;
}

const std::string& GetLaunchActivity() {
	return g_config->launch_activity;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
bool RedZoneProtectionEnabled() {
	return g_config->red_zone_protection_enabled;
}
#endif

const Kyty::GpuV2::GpuV2Config& GetGpuBackendConfig() {
	// Tests of single modules run without a config.
	static const Kyty::GpuV2::GpuV2Config k_default {};
	return g_config != nullptr ? g_config->gpu_backend : k_default;
}

const Keymap& GetKeymap() {
	return g_config->keymap;
}

const std::vector<std::string>& GetGuestArguments() {
	return g_config->guest_arguments;
}

} // namespace Config
