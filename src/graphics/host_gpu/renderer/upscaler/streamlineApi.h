#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_STREAMLINEAPI_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_STREAMLINEAPI_H_

#include <cstddef>
#include <cstdint>

// What DLSS frame generation needs of NVIDIA Streamline 2.14.16, laid out as in the headers in include/ of
// github.com/NVIDIA-RTX/Streamline, tag v2.14.16.
namespace Libs::Graphics::Streamline {

inline constexpr uint64_t SDK_VERSION = 2ull << 48u | 14ull << 32u | 16ull << 16u | 0xfedcu;

// Features.
inline constexpr uint32_t DLSS   = 0;
inline constexpr uint32_t REFLEX = 3;
inline constexpr uint32_t PCL    = 4;
inline constexpr uint32_t DLSS_G = 1000;

// Buffers.
inline constexpr uint32_t DEPTH          = 0;
inline constexpr uint32_t MOTION_VECTORS = 1;
inline constexpr uint32_t HUDLESS_COLOR  = 2;
inline constexpr uint32_t SCALING_INPUT  = 3;
inline constexpr uint32_t SCALING_OUTPUT = 4;
inline constexpr uint32_t EXPOSURE       = 13;

// Results.
inline constexpr int OK                    = 0;
inline constexpr int DRIVER_TOO_OLD        = 2;
inline constexpr int WINDOWS_TOO_OLD       = 3;
inline constexpr int GPU_SCHEDULING_OFF    = 4;
inline constexpr int NO_SUPPORTED_ADAPTER  = 6;
inline constexpr int ADAPTER_NOT_SUPPORTED = 7;
inline constexpr int OUT_OF_VIDEO_MEMORY   = 39; // A warning: the call was done, but the card is over its budget.

enum class Boolean : uint8_t { False, True, Invalid };
// OnlyValidNow: Streamline copies the image in the command buffer it is given.
enum class Lifecycle : uint32_t { OnlyValidNow, ValidUntilPresent, ValidUntilEvaluate };
enum class Marker : uint32_t {
	SimulationStart,
	SimulationEnd,
	RenderSubmitStart,
	RenderSubmitEnd,
	PresentStart,
	PresentEnd
};

struct FrameToken;

struct Guid {
	uint32_t a;
	uint16_t b;
	uint16_t c;
	uint8_t  d[8];
};

struct Base {
	const Base* next = nullptr;
	Guid        type;
	size_t      version;
};
static_assert(sizeof(Base) == 32);

struct Preferences {
	// The caller restores the state of command buffers, no text in the picture, tags belong to a frame.
	// Without the flags that let it load newer files from the internet, which are its default.
	static constexpr uint64_t FLAGS = 1u << 0u | 1u << 1u | 1u << 7u;

	Base            base {nullptr,
	                      {0x1ca10965, 0xbf8e, 0x432b, {0x8d, 0xa1, 0x67, 0x16, 0xd8, 0x79, 0xfb, 0x14}},
	                      1};
	bool            console     = false;
	uint32_t        log_level   = 1;
	const wchar_t** paths       = nullptr;
	uint32_t        path_count  = 0;
	const wchar_t*  log_folder  = nullptr;
	void*           allocate    = nullptr;
	void*           release     = nullptr;
	void (*log)(uint32_t type, const char* text) = nullptr;
	uint64_t        flags          = FLAGS;
	const uint32_t* features       = nullptr;
	uint32_t        feature_count  = 0;
	uint32_t        application_id = 0;
	uint32_t        engine         = 0; // Custom.
	const char*     engine_version = nullptr;
	const char*     project_id     = nullptr;
	uint32_t        render_api     = 2; // Vulkan.
};
static_assert(offsetof(Preferences, console) == 32 && offsetof(Preferences, log_level) == 36 &&
              offsetof(Preferences, paths) == 40 && offsetof(Preferences, path_count) == 48 &&
              offsetof(Preferences, log_folder) == 56 && offsetof(Preferences, log) == 80 &&
              offsetof(Preferences, flags) == 88 && offsetof(Preferences, features) == 96 &&
              offsetof(Preferences, feature_count) == 104 &&
              offsetof(Preferences, application_id) == 108 && offsetof(Preferences, engine) == 112 &&
              offsetof(Preferences, engine_version) == 120 &&
              offsetof(Preferences, project_id) == 128 && offsetof(Preferences, render_api) == 136 &&
              sizeof(Preferences) == 144);

struct AdapterInfo {
	Base           base {nullptr,
	                     {0x0677315f, 0xa746, 0x4492, {0x9f, 0x42, 0xcb, 0x61, 0x42, 0xc9, 0xc3, 0xd4}},
	                     1};
	const uint8_t* luid            = nullptr; // Without it, only whether any card can do it is checked.
	uint32_t       luid_size       = 0;
	void*          physical_device = nullptr;
};
static_assert(offsetof(AdapterInfo, luid) == 32 && offsetof(AdapterInfo, luid_size) == 40 &&
              offsetof(AdapterInfo, physical_device) == 48 && sizeof(AdapterInfo) == 56);

struct Resource {
	Base     base {nullptr,
	               {0x3a9d70cf, 0x2418, 0x4b72, {0x83, 0x91, 0x13, 0xf8, 0x72, 0x1c, 0x72, 0x61}},
	               1};
	uint8_t  type         = 0; // Texture.
	void*    image        = nullptr;
	void*    memory       = nullptr;
	void*    view         = nullptr;
	uint32_t layout       = 0;
	uint32_t width        = 0;
	uint32_t height       = 0;
	uint32_t format       = 0;
	uint32_t mip_levels   = 1;
	uint32_t array_layers = 1;
	uint64_t address      = 0;
	uint32_t create_flags = 0;
	uint32_t usage        = 0;
	uint32_t internal     = 0;
};
static_assert(offsetof(Resource, type) == 32 && offsetof(Resource, image) == 40 &&
              offsetof(Resource, memory) == 48 && offsetof(Resource, view) == 56 &&
              offsetof(Resource, layout) == 64 && offsetof(Resource, width) == 68 &&
              offsetof(Resource, height) == 72 && offsetof(Resource, format) == 76 &&
              offsetof(Resource, mip_levels) == 80 && offsetof(Resource, array_layers) == 84 &&
              offsetof(Resource, address) == 88 && offsetof(Resource, create_flags) == 96 &&
              offsetof(Resource, usage) == 100 && sizeof(Resource) == 112);

struct Extent {
	uint32_t top    = 0;
	uint32_t left   = 0;
	uint32_t width  = 0;
	uint32_t height = 0;
};

struct ResourceTag {
	Base            base {nullptr,
	                      {0x4c6a5aad, 0xb445, 0x496c, {0x87, 0xff, 0x1a, 0xf3, 0x84, 0x5b, 0xe6, 0x53}},
	                      1};
	const Resource* resource  = nullptr;
	uint32_t        buffer    = 0;
	Lifecycle       lifecycle = Lifecycle::OnlyValidNow;
	Extent          extent;
};
static_assert(offsetof(ResourceTag, resource) == 32 && offsetof(ResourceTag, buffer) == 40 &&
              offsetof(ResourceTag, lifecycle) == 44 && offsetof(ResourceTag, extent) == 48 &&
              sizeof(ResourceTag) == 64);

struct Viewport {
	Base     base {nullptr,
	               {0x171b6435, 0x9b3c, 0x4fc8, {0x99, 0x94, 0xfb, 0xe5, 0x25, 0x69, 0xaa, 0xa4}},
	               1};
	uint32_t id = 0;
};
static_assert(offsetof(Viewport, id) == 32 && sizeof(Viewport) == 40);

// Rows, for vectors on the left.
struct Matrix {
	float m[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
};

struct Constants {
	Base    base {nullptr,
	              {0xdcd35ad7, 0x4e4a, 0x4bad, {0xa9, 0x0c, 0xe0, 0xc4, 0x9e, 0xb2, 0x3a, 0xfe}},
	              2};
	Matrix  view_to_clip;
	Matrix  clip_to_view;
	Matrix  clip_to_lens;
	Matrix  clip_to_previous;
	Matrix  previous_to_clip;
	float   jitter[2]              = {}; // Pixels.
	float   motion_scale[2]        = {}; // To the width and height of the picture.
	float   pinhole_offset[2]      = {};
	float   position[3]            = {};
	float   up[3]                  = {0, 1, 0};
	float   right[3]               = {1, 0, 0};
	float   forward[3]             = {0, 0, 1};
	float   near_plane             = 0;
	float   far_plane              = 0;
	float   vertical_fov           = 0;
	float   aspect_ratio           = 0;
	float   invalid_motion         = 0; // Read only without camera motion.
	Boolean depth_inverted         = Boolean::True;
	Boolean camera_motion_included = Boolean::True;
	Boolean motion_3d              = Boolean::False;
	Boolean reset                  = Boolean::False;
	Boolean orthographic           = Boolean::False;
	Boolean motion_dilated         = Boolean::False;
	Boolean motion_jittered        = Boolean::False;
	float   least_depth_separation = 40;
};
static_assert(offsetof(Constants, view_to_clip) == 32 && offsetof(Constants, clip_to_view) == 96 &&
              offsetof(Constants, clip_to_lens) == 160 &&
              offsetof(Constants, clip_to_previous) == 224 &&
              offsetof(Constants, previous_to_clip) == 288 && offsetof(Constants, jitter) == 352 &&
              offsetof(Constants, motion_scale) == 360 &&
              offsetof(Constants, pinhole_offset) == 368 && offsetof(Constants, position) == 376 &&
              offsetof(Constants, up) == 388 && offsetof(Constants, right) == 400 &&
              offsetof(Constants, forward) == 412 && offsetof(Constants, near_plane) == 424 &&
              offsetof(Constants, far_plane) == 428 && offsetof(Constants, vertical_fov) == 432 &&
              offsetof(Constants, aspect_ratio) == 436 &&
              offsetof(Constants, invalid_motion) == 440 &&
              offsetof(Constants, depth_inverted) == 444 &&
              offsetof(Constants, camera_motion_included) == 445 &&
              offsetof(Constants, motion_3d) == 446 && offsetof(Constants, reset) == 447 &&
              offsetof(Constants, orthographic) == 448 &&
              offsetof(Constants, motion_dilated) == 449 &&
              offsetof(Constants, motion_jittered) == 450 &&
              offsetof(Constants, least_depth_separation) == 452 && sizeof(Constants) == 456);

struct DlssOptions {
	Base     base {nullptr,
	               {0x6ac826e4, 0x4c61, 0x4101, {0xa9, 0x2d, 0x63, 0x8d, 0x42, 0x10, 0x57, 0xb8}},
	               3};
	uint32_t mode           = 0; // NGX's quality mode plus one; 0 is off.
	uint32_t output_width   = 0;
	uint32_t output_height  = 0;
	float    sharpness      = 0; // Does nothing.
	float    pre_exposure   = 1;
	float    exposure_scale = 1;
	Boolean  hdr            = Boolean::True;
	Boolean  invert_x       = Boolean::False;
	Boolean  invert_y       = Boolean::False;
	uint32_t presets[6]     = {}; // One for each mode, numbered as NGX's.
	Boolean  auto_exposure  = Boolean::False;
	Boolean  upscale_alpha  = Boolean::False;
};
static_assert(offsetof(DlssOptions, mode) == 32 && offsetof(DlssOptions, output_width) == 36 &&
              offsetof(DlssOptions, output_height) == 40 &&
              offsetof(DlssOptions, pre_exposure) == 48 &&
              offsetof(DlssOptions, exposure_scale) == 52 && offsetof(DlssOptions, hdr) == 56 &&
              offsetof(DlssOptions, presets) == 60 && offsetof(DlssOptions, auto_exposure) == 84 &&
              offsetof(DlssOptions, upscale_alpha) == 85 && sizeof(DlssOptions) == 88);

struct DlssOptimalSettings {
	Base     base {nullptr,
	               {0xef1d0957, 0xfd58, 0x4df7, {0xb5, 0x04, 0x8b, 0x69, 0xd8, 0xaa, 0x6b, 0x76}},
	               1};
	uint32_t width      = 0;
	uint32_t height     = 0;
	float    sharpness  = 0;
	uint32_t min_width  = 0;
	uint32_t min_height = 0;
	uint32_t max_width  = 0;
	uint32_t max_height = 0;
};
static_assert(offsetof(DlssOptimalSettings, width) == 32 &&
              offsetof(DlssOptimalSettings, sharpness) == 40 &&
              offsetof(DlssOptimalSettings, min_width) == 44 &&
              offsetof(DlssOptimalSettings, max_height) == 56 && sizeof(DlssOptimalSettings) == 64);

struct DlssgOptions {
	static constexpr uint32_t RETAIN_RESOURCES_WHEN_OFF = 1u << 3u;

	Base     base {nullptr,
	               {0xfac5f1cb, 0x2dfd, 0x4f36, {0xa1, 0xe6, 0x3a, 0x9e, 0x86, 0x52, 0x56, 0xc5}},
	               5};
	uint32_t mode               = 0; // Off, on.
	uint32_t frames_to_generate = 1;
	uint32_t flags              = RETAIN_RESOURCES_WHEN_OFF;
	uint32_t estimate[12]       = {}; // Sizes and formats, for dynamic resolution and an estimate of the memory.
	void*    on_error           = nullptr;
	Boolean  reserved           = Boolean::Invalid;
	uint32_t queue_parallelism  = 0; // The presenting queue waits until the images were read.
	Boolean  recompose_ui       = Boolean::False;
	float    target_frame_rate  = 0;
};
static_assert(offsetof(DlssgOptions, mode) == 32 &&
              offsetof(DlssgOptions, frames_to_generate) == 36 &&
              offsetof(DlssgOptions, flags) == 40 && offsetof(DlssgOptions, estimate) == 44 &&
              offsetof(DlssgOptions, on_error) == 96 && offsetof(DlssgOptions, reserved) == 104 &&
              offsetof(DlssgOptions, queue_parallelism) == 108 &&
              offsetof(DlssgOptions, recompose_ui) == 112 &&
              offsetof(DlssgOptions, target_frame_rate) == 116 && sizeof(DlssgOptions) == 120);

struct DlssgState {
	Base     base {nullptr,
	               {0xcc8ac8e1, 0xa179, 0x44f5, {0x97, 0xfa, 0xe7, 0x41, 0x12, 0xf9, 0xbc, 0x61}},
	               4};
	uint64_t estimated_memory  = 0;
	uint32_t status            = 0; // Bits of what is wrong.
	uint32_t least_size        = 0;
	uint32_t presented         = 0; // Since the last call, real frames too.
	uint32_t most_to_generate  = 0; // Per real frame.
	Boolean  reserved          = Boolean::False;
	Boolean  vsync             = Boolean::False;
	void*    inputs_read       = nullptr;
	uint64_t inputs_read_value = 0;
	Boolean  dynamic           = Boolean::False;
};
static_assert(offsetof(DlssgState, estimated_memory) == 32 && offsetof(DlssgState, status) == 40 &&
              offsetof(DlssgState, least_size) == 44 && offsetof(DlssgState, presented) == 48 &&
              offsetof(DlssgState, most_to_generate) == 52 &&
              offsetof(DlssgState, reserved) == 56 && offsetof(DlssgState, vsync) == 57 &&
              offsetof(DlssgState, inputs_read) == 64 &&
              offsetof(DlssgState, inputs_read_value) == 72 &&
              offsetof(DlssgState, dynamic) == 80 && sizeof(DlssgState) == 88);

struct ReflexOptions {
	Base     base {nullptr,
	               {0xf03af81a, 0x6d0b, 0x4902, {0xa6, 0x51, 0xc4, 0x96, 0x5e, 0x21, 0x54, 0x34}},
	               1};
	uint32_t mode           = 1; // Low latency; 2 with boost.
	uint32_t frame_limit_us = 0;
	bool     use_markers    = false;
	uint16_t virtual_key    = 0;
	uint32_t thread         = 0;
};
static_assert(offsetof(ReflexOptions, mode) == 32 && offsetof(ReflexOptions, frame_limit_us) == 36 &&
              offsetof(ReflexOptions, use_markers) == 40 &&
              offsetof(ReflexOptions, virtual_key) == 42 && offsetof(ReflexOptions, thread) == 44 &&
              sizeof(ReflexOptions) == 48);

struct Functions {
	int (*init)(const Preferences&, uint64_t sdk_version);
	int (*shutdown)();
	int (*is_feature_supported)(uint32_t feature, const AdapterInfo&);
	int (*get_feature_function)(uint32_t feature, const char* name, void*& function);
	int (*get_new_frame_token)(FrameToken*& token, const uint32_t* index);
	int (*set_constants)(const Constants&, const FrameToken&, const Viewport&);
	int (*set_tags)(const FrameToken&, const Viewport&, const ResourceTag*, uint32_t count,
	                void* command);
	int (*evaluate_feature)(uint32_t feature, const FrameToken&, const Base* const* inputs,
	                        uint32_t count, void* command);
	// Of the features, once there is a device.
	int (*dlssg_set_options)(const Viewport&, const DlssgOptions&);
	int (*dlssg_get_state)(const Viewport&, DlssgState&, const DlssgOptions*);
	int (*reflex_set_options)(const ReflexOptions&);
	int (*reflex_sleep)(const FrameToken&);
	int (*pcl_set_marker)(Marker, const FrameToken&);
	int (*dlss_get_optimal_settings)(const DlssOptions&, DlssOptimalSettings&);
	int (*dlss_set_options)(const Viewport&, const DlssOptions&);
};

} // namespace Libs::Graphics::Streamline

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_STREAMLINEAPI_H_
