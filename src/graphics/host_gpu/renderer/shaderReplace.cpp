#include "graphics/host_gpu/renderer/shaderReplace.h"

#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/shaderCompiler.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

namespace Libs::Graphics {

std::unique_ptr<ShaderReplace> ShaderReplace::Make(GraphicContext& graphics) {
	const char* folder = std::getenv("KYTY_SHADER_REPLACE");
	if (folder == nullptr || folder[0] == '\0' || std::string_view(folder) == "0") [[likely]] {
		return nullptr;
	}
	// What the modules rely on everywhere, and the only cards whose results were compared.
	const char* why = graphics.physical_device_properties.vendorID != 0x10deu ? "only for NVIDIA cards"
	                  : !graphics.robust_buffer_access_enabled ? "needs robustBufferAccess2"
	                  : Config::RelaxedShaderFloatEnabled()    ? "not with relaxed shader floats"
	                                                           : nullptr;
	if (why != nullptr) {
		std::fprintf(stderr, "KYTY_SHADER_REPLACE: ignored, %s\n", why);
		return nullptr;
	}
	return std::make_unique<ShaderReplace>(graphics, std::filesystem::path(folder));
}

ShaderReplace::ShaderReplace(GraphicContext& graphics, const std::filesystem::path& folder): m_graphics(graphics) {
	vk::StructureChain<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceVulkan11Properties> properties;
	graphics.physical_device.getProperties2(&properties.get<vk::PhysicalDeviceProperties2>());
	const auto& subgroups = properties.get<vk::PhysicalDeviceVulkan11Properties>();
	m_device.native_f16   = graphics.native_f16_enabled;
	if (subgroups.subgroupSupportedStages & vk::ShaderStageFlagBits::eCompute) {
		m_device.subgroup_operations =
		    static_cast<vk::SubgroupFeatureFlags::MaskType>(subgroups.subgroupSupportedOperations);
	}

	std::vector<std::string> ignored;
	m_files = ReadShaderVariants(folder, ignored);
	for (const auto& file: m_files) m_shaders.push_back(file.shader);
	std::ranges::sort(m_shaders);
	const auto rest = std::ranges::unique(m_shaders);
	m_shaders.erase(rest.begin(), rest.end());

	const char* turns = std::getenv("KYTY_SHADER_REPLACE_TURNS");
	m_takes_turns     = turns != nullptr && std::atoi(turns) == 1 && Turns::Allowed("KYTY_SHADER_REPLACE_TURNS");
	for (const auto& line: ignored) std::fprintf(stderr, "KYTY_SHADER_REPLACE: ignored %s\n", line.c_str());
	std::fprintf(stderr, "KYTY_SHADER_REPLACE: %zu modules for %zu shaders%s, only for measuring\n", m_files.size(),
	             m_shaders.size(), m_takes_turns ? ", in turns" : "");
}

ShaderReplace::~ShaderReplace() {
	Report(true);
	for (auto& [id, variant]: m_variants) {
		if (variant.builder.joinable()) variant.builder.join();
		m_graphics.device.destroyPipeline(variant.pipeline.pipeline, nullptr); // The layouts are the cache's.
	}
}

PipelineCache::Pipeline& ShaderReplace::Choose(const ShaderComputeInputInfo& input, PipelineCache::Pipeline& original) {
	const auto& module = *input.stage.module;
	if (std::ranges::find(m_shaders, module.info.shader_hash) == m_shaders.end()) [[likely]] {
		return original;
	}
	const auto [entry, first] = m_variants.try_emplace(module.id);
	auto& variant             = entry->second;
	if (first) [[unlikely]] {
		Decide(input, original, variant);
	}
	const auto ran = variant.refused                       ? Ran::Refused
	                 : !m_on                               ? Ran::OffTurn
	                 : variant.pipeline.Ready() == nullptr ? Ran::NotBuilt
	                                                       : Ran::Replacement;
	variant.counts[static_cast<size_t>(ran)]++;
	return ran == Ran::Replacement ? variant.pipeline : original;
}

void ShaderReplace::Report(bool at_end) {
	for (auto& [id, variant]: m_variants) {
		auto&    counts = variant.counts;
		uint64_t used   = 0;
		for (size_t i = 0; i < counts.size(); i++) {
			used += counts[i];
			variant.totals[i] += counts[i];
		}
		if (used == 0 && !at_end) continue;
		const auto& shown = at_end ? variant.totals : counts;
		std::fprintf(stderr,
		             "KYTY_SHADER_REPLACE: used%s %016llx variant %016llx: replacement %llu, original %llu in the off turn, "
		             "%llu not built yet, %llu refused (replacement %llu in all)\n",
		             at_end ? " in all" : "", static_cast<unsigned long long>(variant.shader),
		             static_cast<unsigned long long>(id), static_cast<unsigned long long>(shown[0]),
		             static_cast<unsigned long long>(shown[1]), static_cast<unsigned long long>(shown[2]),
		             static_cast<unsigned long long>(shown[3]), static_cast<unsigned long long>(variant.totals[0]));
		counts = {};
	}
}

void ShaderReplace::Decide(const ShaderComputeInputInfo& input, const PipelineCache::Pipeline& original,
                           Variant& variant) {
	const auto&           module = *input.stage.module;
	std::vector<uint32_t> registers;
	variant.shader = module.info.shader_hash;
	BuildStageStaticKey(input, registers);
	const auto  text = DescribeVariant(registers, module.info, module.specialization);
	const auto* file = FindShaderVariant(m_files, module.info.shader_hash, text);
	const auto  why  = file == nullptr ? std::string("no module for this variant, which the log describes")
	                                   : WhyNotReplace(file->spirv, module.info.bindings,
	                                                   {input.threads_num[0], input.threads_num[1], input.threads_num[2]},
	                                                   m_device);
	const auto say = [&](const char* what, const std::string& more) {
		std::fprintf(stderr, "KYTY_SHADER_REPLACE: %s %016llx variant %016llx, %zu buffers: %s (%u replaced, %u refused)\n",
		             what, static_cast<unsigned long long>(module.info.shader_hash),
		             static_cast<unsigned long long>(module.id), module.specialization.buffers.size(), more.c_str(),
		             m_replaced, m_refused);
	};
	if (!why.empty()) {
		m_refused++;
		variant.refused = true;
		say("refused", why);
		Log::WriteToConsoleAndLog("KYTY_SHADER_REPLACE: the refused variant is\n" + text);
		return;
	}
	m_replaced++;
	say("replaced", file->name);

	auto& pipeline = variant.pipeline;
	pipeline.pipeline_layout       = original.pipeline_layout;
	pipeline.descriptor_set_layout = original.descriptor_set_layout;
	pipeline.push_stages           = original.push_stages;
	pipeline.set_writes            = original.set_writes;
	pipeline.uses_push_descriptors = original.uses_push_descriptors;
	pipeline.uses_image_heap       = original.uses_image_heap;
	// Modules move when their program gets another one.
	auto copy    = module;
	copy.module  = CompileSPV(file->spirv, m_graphics.device);
	variant.builder = std::jthread([this, &pipeline, copy = std::move(copy), name = file->name] {
		const auto start = std::chrono::steady_clock::now();
		// Without the cache of the pipelines, so that it holds nothing of these.
		(void)CreatePipelineInternal(m_graphics, pipeline, copy, nullptr);
		m_graphics.device.destroyShaderModule(copy.module, nullptr);
		std::fprintf(stderr, "KYTY_SHADER_REPLACE: %s is built, %.1f s\n", name.c_str(),
		             std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
	});
}

} // namespace Libs::Graphics
