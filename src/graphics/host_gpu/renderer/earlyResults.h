#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYRESULTS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYRESULTS_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace Libs::Graphics {

class RenderContext;

// Small results of the guest's compute queues that its processor waits for, such as the heights of the water. On
// the graphics queue they stand behind all work of the frame before them, which they do not read. So such a
// dispatch also runs on a second compute queue at once, into memory of its own, and the processor's loads take the
// bytes from there. The usual dispatch still runs in its place and is what everything else sees.
// Only a dispatch whose inputs cannot change any more until its place in the order: buffers that the processor
// alone wrote are copied when it is recorded, and images have to lie in their read layout since a tick that is
// done. The submission with the usual dispatch waits for the early one, so what it uses is not written, moved or
// freed before.
class EarlyResults {
public:
	static constexpr uint64_t MaxBytes      = 64 * 1024;  // Written by one dispatch.
	static constexpr uint64_t MaxInputBytes = 256 * 1024; // Of each buffer it reads.

	enum class Refusal : uint8_t { Buffer, Image, Heap, Output, Pipeline, Slot, Count };

	EarlyResults(RenderContext& context, bool checks);
	// Everything that was submitted with a wait for it is done.
	~EarlyResults();
	KYTY_CLASS_NO_COPY(EarlyResults);

	// GPU thread. A thread of the guest waits for bytes that the card still has to write. The shader that writes
	// them runs early from now on.
	void NoteWait(uint64_t vaddr, uint64_t size);
	// GPU thread, right after the dispatch was recorded in `buffer`, a buffer of the graphics queue, with these
	// bindings: runs it early as well if the processor is known to wait for its results.
	void Run(CommandBuffer& buffer, const ShaderStageRuntime& stage, const PreparedBindings& usual,
	         const PipelineCache::Pipeline& pipeline, const uint32_t (&groups)[3]);
	// Any thread: loads bytes that an early dispatch wrote, and waits for it if it still runs. False if there is
	// none, or if it left them alone.
	[[nodiscard]] bool Load(uint64_t vaddr, void* data, uint64_t size);
	// Any thread: something else writes these bytes, or they are in guest memory.
	void Forget(uint64_t vaddr, uint64_t size);

	// With checks the caller of Load waits for the usual result as well, and tells what came of it.
	[[nodiscard]] bool Checks() const noexcept { return m_checks; }
	static void        NoteCheck(bool same, uint64_t later_ns);

	// For the submission that holds the usual dispatches: the last one that runs early.
	[[nodiscard]] vk::Semaphore Timeline() const noexcept { return m_timeline; }
	[[nodiscard]] uint64_t      Started() const noexcept { return m_started; }

private:
	static constexpr uint64_t Slots      = 32;
	static constexpr size_t   MaxShaders = 8;
	static constexpr uint32_t MaxUnread  = 256; // Results in a row that no thread loaded, until it stops.
	// What memory of a slot holds where the shader wrote nothing. No number, and no NaN of the card.
	static constexpr uint32_t Untouched  = 0x7fa5c35au;

	struct Range {
		uint64_t address = 0;
		uint64_t size    = 0;
		uint64_t offset  = 0; // In m_results.
	};
	struct Slot {
		uint64_t           value = 0; // Of the timeline.
		uint64_t           shader = 0;
		std::vector<Range> ranges;    // Without those forgotten.
		bool               loaded   = false;
		bool               compares = false; // GPU thread: the usual results are not there yet.
	};
	struct Shader {
		uint64_t hash   = 0;
		uint32_t unread = 0;
	};
	struct Candidate {
		uint64_t address = 0;
		uint64_t size    = 0;
		uint64_t shader  = 0;
	};

	[[nodiscard]] static uint64_t Blocks(uint64_t vaddr, uint64_t size) noexcept;
	// Without the mutex: false if no range can hold any of the bytes.
	[[nodiscard]] bool MayHold(uint64_t vaddr, uint64_t size) const noexcept;
	[[nodiscard]] bool IsDone(uint64_t value);
	void               WaitFor(uint64_t value);
	// With the mutex: the range that holds these bytes, or null.
	[[nodiscard]] const Range* Find(uint64_t vaddr, uint64_t size, const Slot*& slot) const;
	// Copies what the processor wrote into the range, or refuses.
	[[nodiscard]] bool CopyInput(const PreparedBindings::BufferSource& source, vk::DescriptorBufferInfo& info);
	// The usual results, for a comparison of all bytes once the tick is done.
	void               Compare(CommandBuffer& buffer, Slot& slot, const PreparedBindings& usual,
	                           const ShaderRecompiler::IR::CompiledShaderInfo& program);

	RenderContext&                       m_context;
	const bool                           m_checks;
	Buffer                               m_results; // Slots of MaxBytes.
	Buffer                               m_usual;   // The same of the usual dispatches, with checks.
	vk::Semaphore                        m_timeline = nullptr; // Signaled with the number of each dispatch.
	vk::CommandPool                      m_pool     = nullptr;
	std::array<vk::CommandBuffer, Slots> m_commands {};
	uint64_t                             m_started = 0; // GPU thread.
	std::atomic<uint64_t>                m_done {0};    // Known to be.
	PreparedBindings                     m_bindings;    // Scratch.
	std::array<Candidate, 128>           m_candidates {}; // GPU thread: those written last that could run early.
	size_t                               m_next_candidate = 0;

	std::mutex              m_mutex; // For the next two.
	std::array<Slot, Slots> m_slots;
	std::vector<Shader>     m_shaders; // Those that run early.
	// Around all ranges, and the 64 KiB blocks that they lie in, modulo 64.
	std::atomic<uint64_t>   m_low {UINT64_MAX}, m_high {0}, m_blocks {0};
	std::atomic<bool>       m_any {false};                  // Whether there is a shader.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYRESULTS_H_
