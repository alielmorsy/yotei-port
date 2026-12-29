#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TREECHECK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TREECHECK_H_

#ifdef KYTY_DEBUG_VALID_BUILD

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <memory>

namespace Libs::Graphics {

class RenderContext;
struct ShaderComputeInputInfo;

// Only in the debug build: looks for the cause of the trees whose nodes are their own ancestors, which
// held the card in shaders of Ghost of Yotei until the device was lost (issue 15). The game builds
// trees over its triangles on the card: it sorts their keys, links the nodes, and rotates them in ten
// passes. Before the dispatches that read the sorted keys or walk the links, this copies what they read
// for the CPU. Once the card is done with them, it logs lines with "TREE CHECK": keys out of order, walks
// without end with the links of their cycle, and node counts that differ from those in memory. The first
// few also go to files _kyty_tree_<n>.txt. All on the GPU thread.
class TreeCheck {
public:
	explicit TreeCheck(RenderContext& context);
	~TreeCheck();
	KYTY_CLASS_NO_COPY(TreeCheck);

	[[nodiscard]] static bool Watches(uint64_t shader_hash);
	// Outside a pass, before the dispatch finds its buffers for the last time: this can join some.
	void Examine(const ShaderComputeInputInfo& input);

private:
	struct State;

	void Create();
	void MeasureLaneOrder();

	RenderContext&         m_context;
	std::shared_ptr<State> m_state; // Also of the copies that the card still makes.
	vk::PipelineLayout     m_layout   = nullptr;
	vk::Pipeline           m_pipeline = nullptr;
};

} // namespace Libs::Graphics

#endif

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TREECHECK_H_
