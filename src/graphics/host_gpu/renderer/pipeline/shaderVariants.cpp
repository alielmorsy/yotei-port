#include "graphics/host_gpu/renderer/pipeline/shaderVariants.h"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <fmt/format.h>
#include <fstream>
#include <iterator>
#include <optional>
#include <spirv/unified1/spirv.hpp>
#include <string_view>
#include <system_error>
#include <unordered_map>

namespace Libs::Graphics {

namespace {

// Equal ones in a row share a line.
void AddLines(std::string& out, std::string_view kind, size_t count, auto&& describe) {
	for (size_t first = 0; first < count;) {
		const std::string text = describe(first);
		auto              last = first;
		while (last + 1 < count && describe(last + 1) == text) last++;
		out += first == last ? fmt::format("{} {} {}\n", kind, first, text)
		                     : fmt::format("{} {}-{} {}\n", kind, first, last, text);
		first = last + 1;
	}
}

std::string Number(uint32_t value) {
	return value == UINT32_MAX ? "-" : fmt::format("{}", value);
}

std::string ReadText(const std::filesystem::path& path) {
	std::ifstream file(path, std::ios::binary);
	std::string   text {std::istreambuf_iterator<char>(file), {}};
	std::erase(text, '\r');
	return text;
}

} // namespace

std::string DescribeVariant(std::span<const uint32_t>                           registers,
                            const ShaderRecompiler::IR::CompiledShaderInfo&     info,
                            const ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	std::string out = "registers";
	for (const auto value: registers) out += fmt::format(" {:x}", value);
	out += "\nbindings";
	const auto& bindings = info.bindings;
	for (size_t i = 0; i < bindings.descriptor_counts.size(); i++) {
		if (bindings.descriptor_counts[i] != 0) out += fmt::format(" {}:{}", i, bindings.descriptor_counts[i]);
	}
	out += fmt::format("\ndata push={} threads={} rays={} clip={} tables={} memory={} strides={}\n",
	                   Number(bindings.push_data_start_dword), Number(bindings.dispatch_thread_dword),
	                   Number(bindings.ray_query_dword), Number(bindings.clip_space_dword),
	                   Number(bindings.table_offset_dword), bindings.memory_offset_dword, bindings.runtime_strides);
	// Where a resource is bound, as it mostly is at its own number.
	const auto place = [](uint32_t descriptor, size_t index) {
		return descriptor == UINT32_MAX ? std::string("-")
		                                : fmt::format("{:+}", static_cast<int64_t>(descriptor) - static_cast<int64_t>(index));
	};
	AddLines(out, "buffer", specialization.buffers.size(), [&](size_t i) {
		const auto& b = specialization.buffers[i];
		return fmt::format("stride={:x} format={} swizzle={:x} empty={}{} table={} search={} place={}", b.packed_stride,
		                   static_cast<uint32_t>(b.descriptor_format), b.descriptor_swizzle, int {b.zero_stride_oob},
		                   int {b.scalar_empty}, Number(b.indirect_root), b.indirect_search_iterations,
		                   i < info.info.buffers.size() ? place(info.info.buffers[i].descriptor_index, i) : "?");
	});
	AddLines(out, "image", specialization.images.size(), [&](size_t i) {
		const auto& m = specialization.images[i];
		return fmt::format("class={} number={} dimension={} mips={} conversion={} swizzle={:x} srgb={} table={} search={} "
		                   "flags={}{}{} place={}",
		                   i < info.info.images.size() ? static_cast<int>(info.info.images[i].resource_class) : -1,
		                   static_cast<uint32_t>(m.numeric_class), static_cast<uint32_t>(m.dimension), m.mip_count,
		                   static_cast<uint32_t>(m.conversion_format), m.shader_swizzle,
		                   static_cast<uint32_t>(m.srgb_decode), Number(m.indirect_root), m.indirect_search_iterations,
		                   int {m.cube}, int {m.fmask}, int {m.heap},
		                   i < info.info.images.size() ? place(info.info.images[i].descriptor_index, i) : "?");
	});
	AddLines(out, "sampler", specialization.samplers.size(), [&](size_t i) {
		const auto& s = specialization.samplers[i];
		return fmt::format("table={} search={} unnormalized={}", Number(s.indirect_root), s.indirect_search_iterations,
		                   int {s.force_unnormalized});
	});
	return out;
}

std::string WhyNotReplace(std::span<const uint32_t> spirv, const ShaderRecompiler::IR::Bindings& bindings,
                          const std::array<uint32_t, 3>& group, const VariantDevice& device) {
	if (spirv.size() < 5 || spirv[0] != spv::MagicNumber) return "no SPIR-V";

	struct Array {
		uint32_t element = 0, length = 0;
	};
	struct Variable {
		uint32_t pointer = 0, id = 0;
		uint32_t storage = 0;
	};
	std::unordered_map<uint32_t, uint32_t> constants, pointees, binding_of, set_of;
	std::unordered_map<uint32_t, Array>    arrays;
	std::vector<uint32_t>                  runtime_arrays;
	std::vector<Variable>                  variables;
	std::optional<std::array<uint32_t, 3>> local_size;
	uint32_t                               entries = 0;

	const auto subgroup = [&](uint32_t operation) { return (device.subgroup_operations & operation) != 0u; };
	const auto has      = [&](uint32_t capability) {
		switch (capability) {
			// WindowContext requires these, or they need nothing.
			case spv::CapabilityShader:
			case spv::CapabilityInt64:
			case spv::CapabilityStorageBuffer8BitAccess:
			case spv::CapabilityStorageBuffer16BitAccess:
			case spv::CapabilityStorageImageWriteWithoutFormat:
			case spv::CapabilityPhysicalStorageBufferAddresses:
			case spv::CapabilityShaderNonUniform:
			case spv::CapabilitySampledImageArrayNonUniformIndexing:
			case spv::CapabilityStorageBufferArrayNonUniformIndexing:
			case spv::CapabilitySignedZeroInfNanPreserve: return true; // Of 32 bits; for 16 see the modes.
			case spv::CapabilityFloat16:
			case spv::CapabilityRoundingModeRTE: return device.native_f16;
			case spv::CapabilityGroupNonUniform: return subgroup(0x1u);           // VK_SUBGROUP_FEATURE_BASIC_BIT
			case spv::CapabilityGroupNonUniformVote: return subgroup(0x2u);       // ..._VOTE_BIT
			case spv::CapabilityGroupNonUniformArithmetic: return subgroup(0x4u); // ..._ARITHMETIC_BIT
			case spv::CapabilityGroupNonUniformBallot: return subgroup(0x8u);     // ..._BALLOT_BIT
			default: return false;
		}
	};
	for (size_t at = 5; at < spirv.size();) {
		const auto words = spirv[at] >> spv::WordCountShift;
		if (words == 0 || words > spirv.size() - at) return "damaged SPIR-V";
		const auto op   = spirv[at] & spv::OpCodeMask;
		const auto args = spirv.subspan(at + 1, words - 1);
		at += words;
		const auto least = [&](size_t count) { return args.size() >= count; };
		switch (op) {
			case spv::OpCapability:
				if (!least(1)) return "damaged SPIR-V";
				if (!has(args[0])) return fmt::format("the device lacks capability {}, or it is not known here", args[0]);
				break;
			case spv::OpEntryPoint: {
				uint32_t name[2] {};
				if (!least(4)) return "damaged SPIR-V";
				std::copy_n(args.begin() + 2, 2, name);
				if (args[0] != spv::ExecutionModelGLCompute || std::memcmp(name, "main\0\0\0", 8) != 0) {
					return "the entry point is not a compute shader main";
				}
				entries++;
				break;
			}
			case spv::OpExecutionMode:
				if (!least(2)) return "damaged SPIR-V";
				if (args[1] == spv::ExecutionModeLocalSize && least(5)) {
					local_size = {args[2], args[3], args[4]};
				} else if (const bool wide = least(3) && args[2] == 32u, half = least(3) && args[2] == 16u && device.native_f16;
				           !(args[1] == spv::ExecutionModeSignedZeroInfNanPreserve && (wide || half)) &&
				           !(args[1] == spv::ExecutionModeRoundingModeRTE && half)) {
					return fmt::format("the device lacks execution mode {}, or it is not known here", args[1]);
				}
				break;
			case spv::OpExecutionModeId: return "an execution mode by id";
			case spv::OpDecorate:
				if (!least(2)) return "damaged SPIR-V";
				if (args[1] == spv::DecorationBinding && least(3)) binding_of[args[0]] = args[2];
				if (args[1] == spv::DecorationDescriptorSet && least(3)) set_of[args[0]] = args[2];
				break;
			case spv::OpConstant:
				if (args.size() == 3) constants[args[1]] = args[2];
				break;
			case spv::OpTypeArray:
				if (!least(3)) return "damaged SPIR-V";
				arrays[args[0]] = {args[1], args[2]};
				break;
			case spv::OpTypeRuntimeArray:
				if (!least(1)) return "damaged SPIR-V";
				runtime_arrays.push_back(args[0]);
				break;
			case spv::OpTypePointer:
				if (!least(3)) return "damaged SPIR-V";
				pointees[args[0]] = args[2];
				break;
			case spv::OpVariable:
				if (!least(3)) return "damaged SPIR-V";
				variables.push_back({args[0], args[1], args[2]});
				break;
			default: break;
		}
	}
	if (entries != 1) return fmt::format("{} entry points", entries);
	if (!local_size) return "no size of the group";
	if (*local_size != group) {
		return fmt::format("groups of {}x{}x{}, the guest's have {}x{}x{}", (*local_size)[0], (*local_size)[1],
		                   (*local_size)[2], group[0], group[1], group[2]);
	}

	decltype(bindings.descriptor_counts) counts {};
	bool                                 pushes = false;
	for (const auto& variable: variables) {
		if (variable.storage == spv::StorageClassPushConstant) {
			pushes = true;
			continue;
		}
		if (variable.storage != spv::StorageClassUniformConstant && variable.storage != spv::StorageClassUniform &&
		    variable.storage != spv::StorageClassStorageBuffer) {
			continue;
		}
		const auto binding = binding_of.find(variable.id), set = set_of.find(variable.id);
		const auto type    = pointees.find(variable.pointer);
		if (binding == binding_of.end() || set == set_of.end() || set->second != 0u || binding->second >= counts.size() ||
		    type == pointees.end() || std::ranges::find(runtime_arrays, type->second) != runtime_arrays.end()) {
			return "a resource without a place in set 0";
		}
		uint32_t count = 1;
		if (const auto array = arrays.find(type->second); array != arrays.end()) {
			const auto length = constants.find(array->second.length);
			if (length == constants.end()) return "an array of unknown length";
			count = length->second;
		}
		auto& known = counts[binding->second];
		if (known != 0 && known != count) return fmt::format("two sizes of binding {}", binding->second);
		known = count;
	}
	for (size_t i = 0; i < counts.size(); i++) {
		if (counts[i] != bindings.descriptor_counts[i]) {
			return fmt::format("binding {} has {} descriptors, not {}", i, counts[i], bindings.descriptor_counts[i]);
		}
	}
	if (pushes != bindings.UsesPushData() || (pushes && bindings.push_data_start_dword != 0)) {
		return "push constants differ";
	}
	return {};
}

std::vector<ShaderVariant> ReadShaderVariants(const std::filesystem::path& folder, std::vector<std::string>& ignored) {
	std::vector<std::filesystem::path> paths;
	std::error_code                    error;
	for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
		if (it->path().extension() == ".spv") paths.push_back(it->path());
	}
	if (error) ignored.push_back("the folder: " + error.message());
	std::ranges::sort(paths);
	std::vector<ShaderVariant> variants;
	for (const auto& path: paths) {
		ShaderVariant variant;
		const auto    stem   = path.stem().u8string();
		variant.name         = std::string(stem.begin(), stem.end());
		const auto* begin    = variant.name.data();
		const auto  refuse   = [&](const char* why) { ignored.push_back(variant.name + ": " + why); };
		const auto  [end, failed] =
		    std::from_chars(begin, begin + std::min<size_t>(variant.name.size(), 16), variant.shader, 16);
		if (failed != std::errc {} || end != begin + 16 || variant.name.size() < 17 || *end != '_') {
			refuse("the name does not begin with the hash of a shader");
			continue;
		}
		auto text       = path;
		variant.variant = ReadText(text.replace_extension(".txt"));
		if (variant.variant.empty()) {
			refuse("no text that says for which variant it is");
			continue;
		}
		std::ifstream     file(path, std::ios::binary);
		const std::string bytes {std::istreambuf_iterator<char>(file), {}};
		variant.spirv.resize(bytes.size() / sizeof(uint32_t));
		std::memcpy(variant.spirv.data(), bytes.data(), variant.spirv.size() * sizeof(uint32_t));
		if (bytes.size() % sizeof(uint32_t) != 0 || variant.spirv.size() < 5 || variant.spirv[0] != spv::MagicNumber) {
			refuse("no SPIR-V");
			continue;
		}
		if (FindShaderVariant(variants, variant.shader, variant.variant) != nullptr) {
			refuse("another file is for the same variant");
			continue;
		}
		variants.push_back(std::move(variant));
	}
	return variants;
}

const ShaderVariant* FindShaderVariant(std::span<const ShaderVariant> variants, uint64_t shader,
                                       std::string_view variant) {
	const auto found = std::ranges::find_if(
	    variants, [&](const ShaderVariant& v) { return v.shader == shader && v.variant == variant; });
	return found != variants.end() ? &*found : nullptr;
}

} // namespace Libs::Graphics
