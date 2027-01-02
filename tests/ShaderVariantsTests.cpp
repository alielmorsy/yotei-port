#include "graphics/host_gpu/renderer/pipeline/shaderVariants.h"

#include <gtest/gtest.h>

#include <cstring>
#include <fstream>
#include <initializer_list>
#include <spirv/unified1/spirv.hpp>

namespace Libs::Graphics {
namespace {

namespace IR = ShaderRecompiler::IR;

constexpr uint64_t Shader = 0x0123456789abcdefull; // Of no game.

// Made up: group 4 x 2 x 1, `buffers` storage buffers at binding 0 and, with pushes, push constants.
struct Module {
	uint32_t buffers    = 6;
	bool     pushes     = false;
	uint32_t capability = spv::CapabilityInt64;
	uint32_t half_mode  = 0; // An execution mode for 16 bits.

	[[nodiscard]] std::vector<uint32_t> Words() const {
		std::vector<uint32_t> out {spv::MagicNumber, 0x10600u, 0u, 32u, 0u};
		const auto            add = [&](spv::Op op, std::initializer_list<uint32_t> args) {
			out.push_back(static_cast<uint32_t>(args.size() + 1) << spv::WordCountShift | op);
			out.insert(out.end(), args);
		};
		uint32_t name = 0;
		std::memcpy(&name, "main", 4);
		add(spv::OpCapability, {spv::CapabilityShader});
		add(spv::OpCapability, {capability});
		add(spv::OpEntryPoint, {spv::ExecutionModelGLCompute, 1, name, 0});
		add(spv::OpExecutionMode, {1, spv::ExecutionModeLocalSize, 4, 2, 1});
		if (half_mode != 0) add(spv::OpExecutionMode, {1, half_mode, 16});
		add(spv::OpDecorate, {2, spv::DecorationDescriptorSet, 0});
		add(spv::OpDecorate, {2, spv::DecorationBinding, 0});
		add(spv::OpTypeInt, {3, 32, 0});
		add(spv::OpConstant, {3, 4, buffers});
		add(spv::OpTypeStruct, {5, 3});
		add(spv::OpTypeArray, {6, 5, 4});
		add(spv::OpTypePointer, {7, spv::StorageClassStorageBuffer, 6});
		add(spv::OpVariable, {7, 2, spv::StorageClassStorageBuffer});
		if (pushes) {
			add(spv::OpTypePointer, {8, spv::StorageClassPushConstant, 5});
			add(spv::OpVariable, {8, 9, spv::StorageClassPushConstant});
		}
		return out;
	}
};

struct Guest {
	IR::CompiledShaderInfo     info;
	IR::ResourceSpecialization specialization;
	std::vector<uint32_t>      registers {2, 0x40};

	Guest() {
		info.bindings.descriptor_counts[0] = 6;
		specialization.buffers.resize(6);
		info.info.buffers.resize(6);
		for (uint32_t i = 0; i < 6; i++) {
			specialization.buffers[i].packed_stride  = i == 0 ? 16u : 4u;
			info.info.buffers[i].descriptor_index = i;
		}
	}
	[[nodiscard]] std::string Text() const { return DescribeVariant(registers, info, specialization); }
};

constexpr std::array<uint32_t, 3> Group {4, 2, 1};
constexpr VariantDevice           Device {.subgroup_operations = 0xffu, .native_f16 = true};

TEST(ShaderVariants, DescribesWhatAModuleReliesOn) {
	const auto text = Guest().Text();
	EXPECT_EQ(text, "registers 2 40\nbindings 0:6\ndata push=- threads=- rays=- clip=- tables=- memory=0 strides=0\n"
	                "buffer 0 stride=10 format=0 swizzle=fac empty=00 table=- search=0 place=+0\n"
	                "buffer 1-5 stride=4 format=0 swizzle=fac empty=00 table=- search=0 place=+0\n");
	const auto differs = [&](auto&& change) {
		Guest guest;
		change(guest);
		return guest.Text() != text;
	};
	EXPECT_TRUE(differs([](Guest& g) { g.registers[1] = 0x20; }));
	EXPECT_TRUE(differs([](Guest& g) { g.info.bindings.descriptor_counts[0] = 7; }));
	EXPECT_TRUE(differs([](Guest& g) { g.info.bindings.memory_offset_dword = 1; }));
	EXPECT_TRUE(differs([](Guest& g) { g.info.info.buffers[3].descriptor_index = 4; }));
	EXPECT_TRUE(differs([](Guest& g) { g.specialization.buffers[3].packed_stride |= 1u << 14u; })); // Tiled.
	EXPECT_TRUE(differs([](Guest& g) { g.specialization.buffers[5].descriptor_format = Prospero::BufferFormat::k8UNorm; }));
	EXPECT_TRUE(differs([](Guest& g) { g.specialization.images.resize(1); }));
	// Read at run time, so it makes no other variant.
	EXPECT_FALSE(differs([](Guest& g) { g.specialization.buffers[3].indirect_mapping_offset = 99; }));
}

TEST(ShaderVariants, RefusesWhatDoesNotFit) {
	const Guest guest;
	const auto  why = [&](const Module& module, const VariantDevice& device = Device) {
		return WhyNotReplace(module.Words(), guest.info.bindings, Group, device);
	};
	EXPECT_EQ(why({}), "");
	EXPECT_EQ(why({.buffers = 5}), "binding 0 has 5 descriptors, not 6");
	EXPECT_EQ(why({.pushes = true}), "push constants differ");
	EXPECT_NE(why({.capability = spv::CapabilityInt8}), ""); // Not on with every setting.
	EXPECT_NE(why({.half_mode = spv::ExecutionModeRoundingModeRTZ}), "");
	EXPECT_EQ(why({.capability = spv::CapabilityFloat16, .half_mode = spv::ExecutionModeRoundingModeRTE}), "");
	EXPECT_NE(why({.capability = spv::CapabilityFloat16}, {.subgroup_operations = 0xffu}), "");
	EXPECT_NE(why({.half_mode = spv::ExecutionModeSignedZeroInfNanPreserve}, {.subgroup_operations = 0xffu}), "");
	EXPECT_NE(why({.capability = spv::CapabilityGroupNonUniformBallot}, {.subgroup_operations = 1u}), "");
	EXPECT_NE(WhyNotReplace(Module().Words(), guest.info.bindings, {8, 2, 1}, Device), "");

	auto more = guest.info.bindings;
	more.descriptor_counts[51] = 1; // The replacement lacks it.
	EXPECT_NE(WhyNotReplace(Module().Words(), more, Group, Device), "");
	auto cut = Module().Words();
	cut.pop_back();
	EXPECT_EQ(WhyNotReplace(cut, guest.info.bindings, Group, Device), "damaged SPIR-V");
	EXPECT_EQ(WhyNotReplace({}, guest.info.bindings, Group, Device), "no SPIR-V");
}

TEST(ShaderVariants, FindsOnlyTheVariantOfTheText) {
	const auto folder = std::filesystem::temp_directory_path() / "kyty_shader_variants_test";
	std::filesystem::remove_all(folder);
	std::filesystem::create_directories(folder);
	const auto write = [&](const char* name, std::string_view bytes) {
		std::ofstream(folder / name, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
	};
	const auto words = Module().Words();
	const std::string_view spirv {reinterpret_cast<const char*>(words.data()), words.size() * sizeof(uint32_t)};
	const auto             text = Guest().Text();
	write("0123456789abcdef_a.spv", spirv);
	write("0123456789abcdef_a.txt", text);
	write("0123456789abcdef_b.spv", spirv); // The same variant again.
	write("0123456789abcdef_b.txt", text);
	write("0123456789abcdef_c.spv", spirv); // No text.
	write("0123456789abcdef_d.spv", "none");
	write("0123456789abcdef_d.txt", "other");
	write("name.spv", spirv);

	std::vector<std::string> ignored;
	const auto               variants = ReadShaderVariants(folder, ignored);
	ASSERT_EQ(variants.size(), 1u);
	EXPECT_EQ(ignored.size(), 4u);
	EXPECT_EQ(variants[0].spirv, words);
	EXPECT_EQ(FindShaderVariant(variants, Shader, text), &variants[0]);
	EXPECT_EQ(FindShaderVariant(variants, Shader + 1, text), nullptr);
	EXPECT_EQ(FindShaderVariant(variants, Shader, text + " "), nullptr);
	Guest other;
	other.specialization.buffers[5].descriptor_format = Prospero::BufferFormat::k8SInt;
	EXPECT_EQ(FindShaderVariant(variants, Shader, other.Text()), nullptr);

	ignored.clear();
	EXPECT_TRUE(ReadShaderVariants(folder / "none", ignored).empty());
	EXPECT_EQ(ignored.size(), 1u);
	std::filesystem::remove_all(folder);
}

} // namespace
} // namespace Libs::Graphics

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
