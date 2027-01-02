#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERREPLACE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERREPLACE_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderVariants.h"
#include "graphics/host_gpu/renderer/turns.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// Temporary, for measuring: runs compute modules written by hand in place of those the recompiler makes of the same
// guest shaders. They are not part of the emulator, as they come from the code of a game.
//
// KYTY_SHADER_REPLACE=<folder>: of <hash of the shader>_<any>.spv and .txt, see ShaderVariant. Only a variant whose
// description is the text to the letter is replaced, and only where the card was compared. All others run as always.
// KYTY_SHADER_REPLACE_TURNS=1: 20 s with them and 20 s without, as KYTY_TURNS.
class ShaderReplace {
public:
	// Null without KYTY_SHADER_REPLACE.
	[[nodiscard]] static std::unique_ptr<ShaderReplace> Make(GraphicContext& graphics);
	ShaderReplace(GraphicContext& graphics, const std::filesystem::path& folder);
	// The card has to be idle.
	~ShaderReplace();
	KYTY_CLASS_NO_COPY(ShaderReplace);

	// GPU thread, at the end of a frame.
	void NextFrame(int64_t seconds) {
		if (std::exchange(m_period, seconds / 20) != seconds / 20) [[unlikely]] {
			Report(false); // Turns change at the same time, so the counts are of one turn.
		}
		if (m_takes_turns) m_on = m_turns.Next(seconds);
	}
	// GPU thread: the pipeline to bind for the dispatch, with the layouts of `original`. That is `original` until a
	// thread has built the other one.
	[[nodiscard]] PipelineCache::Pipeline& Choose(const ShaderComputeInputInfo& input, PipelineCache::Pipeline& original);

private:
	// What a dispatch ran: the replacement, or the original and why.
	enum class Ran : uint8_t { Replacement, OffTurn, NotBuilt, Refused, Count };
	using Counts = std::array<uint64_t, static_cast<size_t>(Ran::Count)>;
	struct Variant {
		PipelineCache::Pipeline pipeline; // Without a handle for good if the variant is not replaced.
		std::jthread            builder;
		uint64_t                shader  = 0;
		bool                    refused = false;
		Counts                  counts {}; // Since the last report.
		Counts                  totals {}; // Before that.
	};
	// A line for each variant that was used since the last one; at the end for each that ever was.
	void Report(bool at_end);
	void Decide(const ShaderComputeInputInfo& input, const PipelineCache::Pipeline& original, Variant& variant);

	GraphicContext&                       m_graphics;
	VariantDevice                         m_device;
	std::vector<ShaderVariant>            m_files;
	std::vector<uint64_t>                 m_shaders; // That m_files has.
	std::unordered_map<uint64_t, Variant> m_variants; // By ShaderModule::id.
	uint32_t                              m_replaced = 0, m_refused = 0;
	Turns                                 m_turns;
	bool                                  m_takes_turns = false;
	bool                                  m_on          = true;
	int64_t                               m_period      = 0; // Of 20 s.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERREPLACE_H_
