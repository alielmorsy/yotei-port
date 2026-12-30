#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PASSPROBE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PASSPROBE_H_

#include "common/common.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/renderer/cullTest.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

namespace HW {
class Context;
} // namespace HW

class RenderContext;
struct DrawTargets;
struct PreparedBindings;

// KYTY_PASS_PROBE=1: once a file _probe is in the working directory, deletes it and examines the next guest
// frame: the images that its passes and dispatches write and those that dispatches and full-screen draws
// read, the begin of the buffers that they write and the range of all their values, the begin of what the
// first user data of shaders that read by address point to, and what is copied to or from GDS, such as the
// counts of indirect dispatches. Writes _probe_<frame>.txt with a line for each, in the
// order of execution: NaN and Inf texels, and the smallest, largest and mean value of each channel. All on
// the GPU thread. Callers test s_active before anything else.
// With a file _gbuffer beside _probe, which it deletes too, it also writes the pictures of the passes with 7
// color targets, the last ones of the G-buffer, and their depth, as the card has them:
// _probe_<frame>_<step>_<target or depth>_<address>_<format>_<width>x<height>.raw.
// A file _cull runs the CullTest over the next 540 frames instead, whose result goes to the log.
class PassProbe {
public:
	static inline const bool s_enabled = [] {
		const char* value = std::getenv("KYTY_PASS_PROBE");
		return value != nullptr && value[0] != '\0' && value[0] != '0';
	}();
	static inline bool       s_active  = false;   // While a frame is examined.
	static inline PassProbe* s_current = nullptr; // Then, for those that do not know the executor.

	explicit PassProbe(RenderContext& context);
	~PassProbe();
	KYTY_CLASS_NO_COPY(PassProbe);

	// Something writes the image: what was found in it is out of date.
	static void NoteWrite(uint64_t serial);
	// Whether so much was recorded that it should be submitted. A single submission of a whole frame could
	// take the card longer than Windows lets it.
	[[nodiscard]] static bool TakesCut();

	// Between two guest frames. next is the number of the one that begins.
	void EndFrame(uint64_t next);
	// Before anything of a draw: ends the noted pass if the color targets in the registers are others.
	void BeforeDraw(const HW::Context& hw);
	// alone: a full-screen draw, examined by itself and not with the pass it is in.
	void BeginDraw(std::string name, const DrawTargets& targets, bool alone);
	void EndDraw(const DrawTargets& targets, std::span<PreparedBindings* const> stages, bool alone);
	// A dispatch, or other work that is not a draw. Ends the noted pass.
	void Begin(std::string name);
	// Around the commands of a draw or dispatch, where the tracked layouts are those recorded and no pass
	// needs to stay open. They leave all layouts as they are.
	void Inputs(std::span<PreparedBindings* const> stages);
	void Outputs(std::span<PreparedBindings* const> stages);
	void Examine(Common::SlotId id, ImageViewInfo view, bool written);
	// The first 4 KiB of a buffer's range, and what is in all of it if it is larger, outside of a pass.
	void Data(std::string text, vk::Buffer buffer, uint64_t offset, uint64_t size);
	// A line without values.
	void Note(std::string text);

private:
	struct Frame;
	struct Target {
		Common::SlotId id;
		uint64_t       serial = 0;
		ImageViewInfo  view;
	};
	// Image serial, format, level, first layer and layers.
	using Seen = std::array<uint64_t, 5>;

	void                   Create();
	void                   EndPass();
	// Copies the first level of an image into a file.
	void                   Picture(Common::SlotId id, const std::string& target);
	// CullTest: puts "visible" over what the game's tests just wrote.
	void                   ReplaceAnswers(const PreparedBindings& stage);
	// What the shader reads by address, if it finds the address in its first two user data dwords.
	void                   AddressReads(const PreparedBindings& stage);
	// Looks through all of a range. Returns the record.
	[[nodiscard]] uint32_t Count(vk::Buffer source, uint64_t offset, uint64_t size);
	void                   Finish();
	[[nodiscard]] uint32_t NewRecord();
	static void            Write(const Frame& frame);

	static inline std::set<Seen> s_seen; // Examined, and not written since.
	static inline uint32_t       s_recorded = 0;

	RenderContext&          m_context;
	vk::DescriptorSetLayout m_descriptors     = nullptr;
	vk::PipelineLayout      m_layout          = nullptr;
	vk::Pipeline            m_pipeline        = nullptr;
	vk::Pipeline            m_volume_pipeline = nullptr;
	vk::Pipeline            m_data_pipeline   = nullptr;
	std::unique_ptr<Frame>  m_frame;
	uint32_t                m_step = 0; // Passes, full-screen draws and dispatches so far.
	std::string             m_name;     // Of the current one, or of the last draw of the noted pass.
	std::vector<Target>     m_targets;  // Of the noted pass.
	uint32_t                m_draws = 0;
	Common::SlotId          m_depth;            // Of the noted pass.
	bool                    m_pictures = false; // There was a file _gbuffer.
	std::vector<std::byte>  m_registers;
	std::optional<CullTest> m_cull; // While it runs, s_active is set and nothing is examined.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PASSPROBE_H_
