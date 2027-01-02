#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

// Host device capabilities and user options that change the emitted SPIR-V. Built once per device.
struct Profile {
	bool maintenance8         = false; // Dynamic texel offsets on image samples.
	bool native_float_min_max = false; // NMin/NMax give the guest's NaN and signed-zero results.
	// OpReadClockKHR Device tick in picoseconds; 0 without shaderDeviceClock.
	uint32_t device_clock_period_ps = 0;
	// Storage buffer elements past the descriptor range, to the byte, read zero and drop writes.
	bool robust_buffer_access = false;
	// 8 and 8_8 sRGB textures sample through sRGB views; without one the shader decodes them.
	bool r8_srgb_views   = false;
	bool r8g8_srgb_views = false;
	// Native float ops: NaN, signed-zero and denormal results may differ from the guest.
	bool relaxed_float = false;
	// f32 arithmetic and compares flush denormals by themselves, except in modules with f64.
	bool flushes_f32_denorms = false;
	// f16 add, multiply, FMA, min and max run as f16vec2 (shaderFloat16 and its rounding mode).
	bool native_f16 = false;
	// Ray queries: recognized traversal loops trace the dispatch's host TLAS.
	bool ray_query = false;
	// Vulkan memory model with device scope: loads can name who must see a store.
	bool vulkan_memory_model = false;
	// Packed 16-bit integer ALU (shaderInt16).
	bool native_i16 = false;
	// Robust image access (robustImageAccess2): direct OpImageFetch can run branchlessly.
	bool robust_image_access = false;
	// Emit ExecutionModeDenormFlushToZero 32 (SPV_KHR_float_controls) for AMD/NVIDIA portability.
	bool denorm_flush_f32 = false;
	// SPV_KHR_float_controls2 (ExecutionModeFPFastMathDefault / FPFastMathMode).
	bool float_controls2 = false;
	// Emit OpDemoteToHelperInvocation (SPIR-V 1.6 / SPV_EXT_demote_to_helper_invocation) instead of OpKill.
	bool demote_to_helper = false;
	// SPV_KHR_workgroup_memory_explicit_layout for vectorized Workgroup LDS loads/stores.
	bool workgroup_explicit_layout = false;
	// Pipeline created with VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT.
	bool require_full_subgroups = false;
	// Opt-in safety-check trust flags (all false by default).
	bool trust_non_wrapping_ssbo_offsets = false;
	bool trust_aligned_bda32             = false;
	bool trust_finite_rays               = false;
	bool trust_valid_vs_position         = false;

	bool operator==(const Profile& other) const = default;
};

inline constexpr Profile DefaultProfile {};

// Where both halves of a wave run in one thread, that many instructions in a row without use of other
// lanes become a loop over the halves instead of being there twice. 0 for never. Set once, before the
// first shader is compiled. Not in the profile, which is part of the records in the shader store.
inline uint32_t g_half_turns = 0;
// A loop has its cost, and shorter stretches than this hardly shorten the compile.
constexpr uint32_t HalfTurnsLeast = 128;
// Modules with fewer words stay without such loops, and those that save little by them. The driver takes 0.3 s
// for one of 35,000 words either way, while some need more registers with loops. 0 for tests of small shaders.
inline uint32_t    g_half_turns_words = 0;
constexpr uint32_t HalfTurnsWords     = 40'000;
// For tests: SPIR-V with such loops fails a check (1) or is not valid (2).
inline uint32_t g_pretend_bad_half_turns = 0;
// Whether the module may have such loops.
bool HasHalfTurns(std::span<const uint32_t> spirv);

// Whether compute shaders with 64-lane waves may run each half as a subgroup of 32. KYTY_WAVE32_CS=0
// keeps both halves in one thread; the shader store has a file for each setting.
bool SplitsWaves();
// What keeps the halves of a compute shader's waves from running as subgroups of their own, or nothing if they
// do. Of a program that is ready to be emitted.
std::string WhyWholeWaves(const IR::Program& program, const ShaderWorkgroupInputInfo* workgroup);
// Whether f16 maths may run in f16. KYTY_NATIVE_F16=0 keeps it in f32, with its own store file too.
bool AllowsNativeF16();

// These place particles on a mesh. Their EXEC at entry is (srt[1] + id < srt[0]) && (id < srt[2]) and
// never grows; then every lane walks the mesh's triangles four times to find its own.
constexpr bool PlacesMeshParticles(uint64_t shader_hash) {
	return shader_hash == 0x9ef8d7490c3c2086ull || shader_hash == 0x2c38c3b24c35f102ull ||
	       shader_hash == 0xc5423e10d3225ce2ull || shader_hash == 0x3c1ecbf1eaf43cf7ull;
}

// What the device has (maxComputeSharedMemorySize), for the tables of these walks; the shader store has a file
// for each value. Set once, before the first shader is compiled.
inline uint32_t g_shared_memory_bytes = 32u * 1024u;

// How often a shader walks the triangles of a mesh as above, or 0 for all others.
constexpr uint32_t MeshWalkCount(uint64_t shader_hash) {
	// Of 02.002.000. Not in PlacesMeshParticles: where their srt words lie was not checked.
	switch (shader_hash) {
		case 0x85345fc443c5178full:
		case 0x73b6a2fc1ccbbf27ull:
		case 0x1644eb398013a14eull:
		case 0x88ed2a5653800e9cull: return 4u;
		case 0xd7587a2c21acb403ull:
		case 0xfabe2a67e496929aull:
		case 0xa893be6e5bb32506ull:
		case 0x503a70b8f33a55bbull:
		case 0xe61c8f3963243550ull:
		case 0x3abc17d816d88696ull:
		case 0x44da548ff7af7310ull:
		case 0x4d48fdfdfeff638full: return 5u;
		default: return PlacesMeshParticles(shader_hash) ? 4u : 0u;
	}
}

// Whether the module has loops of SplitPieceLoops. A driver without VK_KHR_shader_maximal_reconvergence must
// not get it.
bool NeedsMaximalReconvergence(std::span<const uint32_t> spirv);

// Resets and writes backend IDs and descriptor indices; do not emit the same program concurrently.
std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data       = {},
                                  const Profile&       profile         = DefaultProfile,
                                  bool                 emit_debug_info = false,
                                  uint32_t half_turns = g_half_turns);

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_ */
