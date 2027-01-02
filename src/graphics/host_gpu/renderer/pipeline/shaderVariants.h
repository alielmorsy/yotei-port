#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERVARIANTS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERVARIANTS_H_

#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

// A compute module written by hand that can take the place of one variant of a guest shader, see ShaderReplace.
struct ShaderVariant {
	uint64_t              shader = 0;
	std::string           name;    // <hash of the shader>_<any>, of <name>.spv and <name>.txt.
	std::string           variant; // The .txt: what DescribeVariant has to give.
	std::vector<uint32_t> spirv;
};

// Everything a replacement relies on besides the guest's code: the registers of BuildStageStaticKey, the bindings, and
// of each resource the stride, tiles, format and place. Not where the keys of a table start, which modules read.
[[nodiscard]] std::string DescribeVariant(std::span<const uint32_t>                           registers,
                                          const ShaderRecompiler::IR::CompiledShaderInfo&     info,
                                          const ShaderRecompiler::IR::ResourceSpecialization& specialization);

struct VariantDevice {
	uint32_t subgroup_operations = 0;     // VkSubgroupFeatureFlags of compute shaders.
	bool     native_f16          = false; // GraphicContext::native_f16_enabled
};
// Why the SPIR-V cannot run with the layout and groups of the module it would replace on this device. Empty if it can.
// What it does not know it refuses.
[[nodiscard]] std::string WhyNotReplace(std::span<const uint32_t>             spirv,
                                        const ShaderRecompiler::IR::Bindings& bindings,
                                        const std::array<uint32_t, 3>& group, const VariantDevice& device);

// The replacements in a folder. Files that are none are in `ignored`, with the reason.
[[nodiscard]] std::vector<ShaderVariant> ReadShaderVariants(const std::filesystem::path& folder,
                                                            std::vector<std::string>&    ignored);
// Null if none is for exactly this variant.
[[nodiscard]] const ShaderVariant* FindShaderVariant(std::span<const ShaderVariant> variants, uint64_t shader,
                                                     std::string_view variant);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERVARIANTS_H_
