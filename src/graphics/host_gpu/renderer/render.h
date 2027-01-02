#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/dispatchOrder.h"
#include "graphics/host_gpu/renderer/drawCount.h"
#include "graphics/host_gpu/renderer/drawRecipe.h"
#include "graphics/host_gpu/renderer/leaveOut.h"
#include "graphics/host_gpu/renderer/passProbe.h"
#include "graphics/host_gpu/renderer/treeCheck.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/renderer/upscaler/upscaleGuard.h"
#include "graphics/host_gpu/renderer/upscaler/upscaler.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace HW {
class Context;
class UserConfig;
class Shader;
} // namespace HW

struct GraphicContext;
struct DrawCallInfo;
struct DrawEmitInfo;
struct DrawIndexBufferSource;
struct NotedDraw;
class RenderContext;
class CommandScheduler;
struct RenderExecutorTestAccess;

enum class DrawOffsetSource : uint8_t {
	DrawState,
	IndirectArgs,
};

// Why the CPU reads the records of an indirect draw.
enum class CpuRecords : uint8_t {
	None,
	FirstIndex,    // The packet writes each record's first index or number to a register.
	DrawIndex,
	Register,      // It writes the offsets to registers of another stage.
	NoIndexBuffer,
	Shaders,       // Shaders that cannot take them from the GPU, see ResolveDrawEmit.
	Count,
};

// Nonzero address: the GPU reads count Vulkan indirect draw records, stride bytes apart.
struct DrawIndirectArgs {
	uint64_t              address = 0;
	uint32_t              count   = 0;
	uint32_t              stride  = 0;
	ShaderIndirectOffsets offsets;
	uint64_t              count_address = 0; // If nonzero, the GPU reads the count, up to count.
	// Patches: the slots of the evaluation shader that the packet writes. Only the CPU could.
	ShaderIndirectOffsets evaluation_offsets;
};

struct DrawIndexArgs {
	uint32_t         index_count         = 0;
	const void*      index_addr          = nullptr;
	uint32_t         instance_count      = 0;
	uint32_t         index_type_and_size = 0;
	int32_t          base_vertex         = 0;
	uint32_t         first_instance      = 0;
	DrawOffsetSource offset_source       = DrawOffsetSource::DrawState;
	// With indirect records, index_count is INDEX_BUFFER_SIZE.
	DrawIndirectArgs indirect;
};

struct DrawAutoArgs {
	uint32_t         vertex_count   = 0;
	uint32_t         instance_count = 0;
	uint32_t         first_vertex   = 0;
	uint32_t         first_instance = 0;
	DrawOffsetSource offset_source  = DrawOffsetSource::DrawState;
	uint64_t         instance_count_address = 0; // If nonzero, the GPU reads instance_count.
	DrawIndirectArgs indirect;
};

struct SubmitInfo {
	static constexpr uint32_t MaxSemaphores = 5;

	std::array<vk::Semaphore, MaxSemaphores>          wait_semaphores {};
	std::array<uint64_t, MaxSemaphores>               wait_ticks {};
	std::array<vk::PipelineStageFlags, MaxSemaphores> wait_stages {};
	std::array<vk::Semaphore, MaxSemaphores>          signal_semaphores {};
	std::array<uint64_t, MaxSemaphores>               signal_ticks {};
	uint32_t                                          num_wait_semaphores   = 0;
	uint32_t                                          num_signal_semaphores = 0;
	// Whether this work uses what the recording thread submits.
	bool                                              after_recorded        = true;

	void AddWait(vk::Semaphore semaphore, uint64_t tick = 1,
	             vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands) {
		EXIT_IF(semaphore == nullptr || num_wait_semaphores >= MaxSemaphores);
		wait_semaphores[num_wait_semaphores] = semaphore;
		wait_ticks[num_wait_semaphores]      = tick;
		wait_stages[num_wait_semaphores++]   = stage;
	}

	void AddSignal(vk::Semaphore semaphore, uint64_t tick = 1) {
		EXIT_IF(semaphore == nullptr || num_signal_semaphores >= MaxSemaphores);
		signal_semaphores[num_signal_semaphores] = semaphore;
		signal_ticks[num_signal_semaphores++]    = tick;
	}
};

// KYTY_COMPUTE_OVERLAP: 0 puts a barrier after every dispatch, 1 leaves it out between dispatches
// whose descriptors do not conflict, 2 (default) also where the guest does not order them.
[[nodiscard]] int ComputeOverlapLevel();

// Ranges as they come. For a dispatch's few, and for those of many that are mostly dropped unread.
class RangeList {
public:
	void Add(uint64_t address, uint64_t size) {
		EXIT_IF(size == 0 || size > UINT64_MAX - address);
		m_ranges.emplace_back(address, address + size);
	}
	void               Clear() { m_ranges.clear(); }
	[[nodiscard]] bool Empty() const { return m_ranges.empty(); }
	[[nodiscard]] bool Intersects(uint64_t address, uint64_t size) const {
		return std::ranges::any_of(m_ranges, [end = address + size, address](const auto& range) {
			return range.first < end && address < range.second;
		});
	}
	// Whether one of them holds all of it.
	[[nodiscard]] bool Holds(uint64_t begin, uint64_t end) const {
		return std::ranges::any_of(m_ranges, [&](const auto& range) {
			return range.first <= begin && end <= range.second;
		});
	}
	template <typename Func>
	void ForEach(Func&& func) const {
		for (const auto& [begin, end]: m_ranges) func(begin, end);
	}

private:
	std::vector<std::pair<uint64_t, uint64_t>> m_ranges;
};

// What dispatches access: guest buffer ranges and images of their descriptors, and more.
template <typename Ranges>
struct ComputeAccesses {
	Ranges               reads;
	Ranges               writes;
	std::vector<ImageId> images_read;
	std::vector<ImageId> images_written;
	// Those that a dispatch reads and does not write too, or not the same levels and layers of it. With
	// KYTY_DISPATCH_ORDER: of a single dispatch only the latter, ComputeGroup adds the others.
	std::vector<ImageId> images_only_read;
	// Hashes of shaders that read guest memory by address: any of it. They write by descriptor only.
	std::vector<uint64_t> address_readers;
	bool                  any_image = false; // Reads a resident image heap.
	bool                  gds       = false;
	uint64_t              shader    = 0; // Of a single dispatch: its hash.

	// Goes through all ranges of other, and searches these for each.
	[[nodiscard]] std::optional<PerfDiag::ComputeBarrier>
	     Conflict(const ComputeAccesses<RangeList>& other) const;
	// The same for a later dispatch that the console would not hold back: why it has to wait all the same, or None.
	// Two that write the same image do not, as with tiles that the game shares out among shaders, also if both read
	// it. All else that Conflict asks for does, and one of them that only reads the image that the other writes.
	[[nodiscard]] PerfDiag::SoftOrder SoftConflict(const ComputeAccesses<RangeList>& other) const;
	template <typename Other>
	void Merge(const ComputeAccesses<Other>& other);
	void NoteOnlyRead(const ComputeAccesses<RangeList>& other);
	// Keeps the memory: every dispatch and every barrier starts a new list.
	void Clear() {
		reads.Clear();
		writes.Clear();
		images_read.clear();
		images_written.clear();
		images_only_read.clear();
		address_readers.clear();
		any_image = gds = false;
		shader          = 0;
	}
};
using ComputeAccess = ComputeAccesses<RangeList>;

// The dispatches recorded since the last barrier. The guest orders dispatches with waits, flushes
// and labels, and each ends its draw window (BufferCache::EndDrawWindow). Dispatches of one window
// may overlap on the console whatever they access, so only those of earlier windows can conflict.
// order: the window of what really orders them (BufferCache::OrderWindow). Where only the draw window has changed, or
// after Soften, they are compared by SoftConflict. Without an order of its own every draw window is one.
class ComputeGroup {
public:
	[[nodiscard]] std::optional<PerfDiag::ComputeBarrier> Conflict(const ComputeAccess& access,
	                                                               uint64_t window, uint64_t order) {
		using Cause = PerfDiag::ComputeBarrier;
		Enter(window, order);
		if (const auto cause = m_earlier.Conflict(access); cause || !m_has_before) [[likely]] return cause;
		switch (m_before.SoftConflict(access)) {
			case PerfDiag::SoftOrder::None: return std::nullopt;
			case PerfDiag::SoftOrder::Address: return Cause::Address;
			case PerfDiag::SoftOrder::Gds: return Cause::Gds;
			default: return Cause::Access;
		}
	}
	[[nodiscard]] std::optional<PerfDiag::ComputeBarrier> Conflict(const ComputeAccess& access, uint64_t window) {
		return Conflict(access, window, window);
	}
	void Add(const ComputeAccess& access, uint64_t window, uint64_t order) {
		Enter(window, order);
		m_current.Merge(access);
		m_has_current = true;
		if (DispatchOrder::s_mode != 0) [[unlikely]] m_current.NoteOnlyRead(access);
	}
	void Add(const ComputeAccess& access, uint64_t window) { Add(access, window, window); }
	// Those that follow in this window are compared with what it has so far, as the last one was indirect.
	void Soften() {
		if (std::exchange(m_has_current, false)) {
			m_before.Merge(m_current);
			m_current.Clear();
			m_has_before = true;
		}
	}
	void Clear() {
		m_earlier.Clear();
		m_current.Clear();
		m_has_current = false;
		if (std::exchange(m_has_before, false)) [[unlikely]] m_before.Clear();
	}
	// Whether one of them writes any of the bytes by descriptor.
	[[nodiscard]] bool Writes(uint64_t address, uint64_t size) const {
		return m_earlier.writes.Intersects(address, size) || m_current.writes.Intersects(address, size) ||
		       (m_has_before && m_before.writes.Intersects(address, size));
	}
	[[nodiscard]] uint64_t                         Window() const noexcept { return m_window; }
	[[nodiscard]] bool                             HasBefore() const noexcept { return m_has_before; }
	[[nodiscard]] const ComputeAccesses<RangeSet>& Before() const noexcept { return m_before; }
	[[nodiscard]] const ComputeAccesses<RangeSet>& Earlier() const noexcept { return m_earlier; }
	[[nodiscard]] const ComputeAccess&             Current() const noexcept { return m_current; }

private:
	void Enter(uint64_t window, uint64_t order) {
		if (m_window != window) {
			m_window = window;
			if (std::exchange(m_order, order) == order) [[unlikely]] {
				Soften();
				return;
			}
			if (std::exchange(m_has_before, false)) [[unlikely]] {
				m_earlier.Merge(m_before);
				m_before.Clear();
			}
			m_earlier.Merge(m_current);
			m_current.Clear();
			m_has_current = false;
		}
	}

	ComputeAccesses<RangeSet> m_earlier;
	ComputeAccesses<RangeSet> m_before; // Nothing really orders them before those of m_current.
	bool                      m_has_before = false, m_has_current = false;
	// Of the dispatches in m_window, which no other one of it is compared with. Most groups end
	// before their window does.
	ComputeAccess m_current;
	uint64_t      m_window = 0;
	uint64_t      m_order  = 0;
};

class CommandBuffer {
public:
	~CommandBuffer() = default;

	KYTY_CLASS_NO_COPY(CommandBuffer);

	[[nodiscard]] bool IsInvalid() const noexcept { return m_buffer == nullptr; }

	// The buffers of CommandScheduler::RunInPass that a pass takes between the draws recorded here.
	enum class Pieces : uint8_t {
		None,
		Secondary, // It is a mixed pass, for which the device needs maintenance7_enabled.
		Primary,   // It is suspended and resumed around them, which any device can.
	};
	// An open pass that takes pieces goes on for who asks for none.
	void BeginRendering(const RenderState& state, Pieces pieces) const;
	void BeginRendering(const RenderState& state, bool mixed = false) const {
		BeginRendering(state, mixed ? Pieces::Secondary : Pieces::None);
	}
	void EndRendering() const;
	// What the open pass began with, its clears too, as all that resumes a pass has to name the same.
	[[nodiscard]] RenderState PassState() const;
	// Begins a pass, or with the flags a part of one, in any buffer.
	static void BeginPass(vk::CommandBuffer buffer, const RenderState& state, vk::RenderingFlags flags);
	// The number of the pass being recorded, which no other pass has, or 0.
	[[nodiscard]] uint64_t OpenPass() const noexcept { return m_rendering ? m_pass : 0; }

	// For recording any command: first orders it after the dispatches whose barrier is deferred.
	[[nodiscard]] vk::CommandBuffer
	Handle(PerfDiag::ComputeBarrier cause = PerfDiag::ComputeBarrier::Command) const {
		if (m_compute_pending) {
			FlushCompute(cause);
		}
		m_synced        = false;
		m_only_indirect = false;
		m_bda_followed  = true;
		m_touched      = true;
		return m_buffer;
	}
	// Handle for copies outside a pass, after one barrier that makes everything before it visible to
	// everything after it, in place of that of the pending dispatches. The caller ends its copies with a
	// barrier that makes them visible to everything too, so the next writer needs none.
	[[nodiscard]] vk::CommandBuffer SyncAll(PerfDiag::ComputeBarrier cause) const;
	// For state and image barriers of the draw or dispatch being recorded, which need no order
	// against earlier dispatches or bring their own.
	[[nodiscard]] vk::CommandBuffer Native() const noexcept {
		m_touched = true;
		return m_buffer;
	}
	// Around the dispatch commands. Consecutive dispatches that need no order share one barrier; a
	// null access conflicts with everything. storage_writes asks for the order after earlier reads
	// that a writer needs. joins is JoinsCompute's answer for this dispatch: it holds until a
	// command ends the pending dispatches.
	void BeginCompute(const ComputeAccess* access, bool storage_writes, bool joins) const;
	void EndCompute(const ComputeAccess* access, bool writes_memory, bool indirect) const;
	[[nodiscard]] bool ComputePending() const noexcept { return m_compute_pending; }
	// Whether a dispatch with its LDS in a buffer is among the pending ones.
	[[nodiscard]] bool HoldsLds() const noexcept { return m_compute_lds; }
	void               NoteLds() const noexcept { m_compute_lds = m_compute_pending; }
	// The pending dispatches.
	[[nodiscard]] const ComputeGroup& Group() const noexcept { return m_compute_group; }
	[[nodiscard]] bool IsSynced() const noexcept { return m_synced; }
	// Whether a dispatch recorded since the last barrier writes any of the bytes by descriptor. Those that
	// write by address do not stay pending.
	[[nodiscard]] bool ComputeWrites(uint64_t address, uint64_t size) const {
		return m_compute_pending && m_compute_group.Writes(address, size);
	}
	// Whether BeginCompute will put no barrier between the pending dispatches and this one.
	[[nodiscard]] bool JoinsCompute(const ComputeAccess* access, bool storage_writes) const {
		return m_compute_pending && !ComputeBarrierCause(access, storage_writes);
	}
	// Uploads CPU-written memory for a dispatch that reads by address, once per draw window: the
	// guest wrote what its dispatches read before the window began. A new buffer brings pages that were
	// not uploaded, so a change of the page table makes the next dispatch look again.
	void PrepareComputeBda() const;
	[[nodiscard]] GraphicContext&   GetGraphics() const noexcept { return m_graphics; }
	[[nodiscard]] RenderContext&    GetContext() const noexcept { return m_context; }
	[[nodiscard]] HW::Context&      GetRegisters() const noexcept { return *m_registers; }
	[[nodiscard]] HW::UserConfig&   GetUserConfig() const noexcept { return *m_user_config; }
	[[nodiscard]] HW::Shader&       GetShaders() const noexcept { return *m_shaders; }

private:
	explicit CommandBuffer(CommandScheduler& scheduler);
	void Bind(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders) noexcept {
		m_registers   = &registers;
		m_user_config = &user_config;
		m_shaders     = &shaders;
	}

	void Begin();
	void End() const;
	void FlushCompute(PerfDiag::ComputeBarrier cause) const;
	void EndComputeGroup(PerfDiag::ComputeBarrier cause) const;
	[[nodiscard]] std::optional<PerfDiag::ComputeBarrier>
	ComputeBarrierCause(const ComputeAccess* access, bool storage_writes) const;
	// BufferCache::OrderWindow if DispatchOrder is on, else the draw window.
	[[nodiscard]] uint64_t OrderWindow() const;
	// KYTY_DISPATCH_ORDER=2, before the dispatch: whether it would overlap all of m_wished with 1. Notes its pairs.
	[[nodiscard]] bool NotePairs(const ComputeAccess* access, bool storage_writes) const;

	RenderContext&      m_context;
	GraphicContext&     m_graphics;
	vk::CommandBuffer   m_buffer = nullptr;
	mutable RenderState m_render_state;
	mutable bool        m_rendering   = false;
	mutable Pieces      m_pieces      = Pieces::None; // Of the open pass.
	mutable bool        m_depth_cleared = false, m_stencil_cleared = false; // When it began.
	mutable uint64_t    m_pass        = 0;
	static inline uint64_t s_passes   = 0; // GPU thread.
	// Dispatches recorded since the last barrier.
	mutable ComputeGroup  m_compute_group;
	mutable bool          m_compute_pending = false;
	mutable bool          m_compute_writes  = false;
	mutable bool          m_compute_lds     = false;
	// Nothing but barriers and dispatches waiting for one follows a full barrier.
	mutable bool          m_synced          = false;
	// For KYTY_DISPATCH_ORDER=2: m_synced is false for nothing but an indirect dispatch, and the dispatches since
	// the last barrier that 1 would have left.
	struct Wished {
		ComputeAccess access;
		uint64_t      window = 0, order = 0;
		uint32_t      piece          = 0; // Counts up after each indirect dispatch.
		uint64_t      image_barriers = 0; // PerfDiag's count behind it.
	};
	mutable bool                m_only_indirect = false;
	mutable std::vector<Wished> m_wished;
	mutable uint32_t            m_piece = 0;
	// Whether anything was recorded since the scheduler began the buffer.
	mutable bool          m_touched         = false;
	static constexpr uint64_t NoWindow      = UINT64_MAX;
	// The draw window, submission, state of the page table and release PrepareComputeBda last uploaded for.
	mutable uint64_t          m_bda_window   = NoWindow;
	mutable uint64_t          m_bda_tick     = 0;
	mutable uint64_t          m_bda_table    = 0;
	mutable uint64_t          m_bda_release  = 0;
	mutable bool              m_bda_followed = false; // By any other command.
	HW::Context*        m_registers   = nullptr;
	HW::UserConfig*     m_user_config = nullptr;
	HW::Shader*         m_shaders     = nullptr;

	friend class CommandScheduler;
};

namespace Pssr {
struct Request;
}

// What may explain wrong shadows, plus tessellation session stats. Told when first seen, and in all
// when the window closes.
class ShadowProbes {
public:
	ShadowProbes() = default;
	explicit ShadowProbes(RenderContext* context): m_context(context) {}

	void NoteDepthBias(vk::Format format, const HW::PolyOffset& offset);
	// A tessellation draw that was dropped.
	void NoteDroppedPatches(const CommandBuffer& buffer, TessDropReason reason, uint64_t cpu_ns);
	// A tessellation draw that was recorded.
	void NoteTessDraw(const CommandBuffer& buffer, uint32_t vertex_count, uint32_t instance_count,
	                  const DrawRenderState& state, const DrawTargets& targets, bool indirect_gpu,
	                  bool indirect_cpu, uint64_t cpu_ns);
	// An indirect tessellation draw that the GPU could not do.
	void NoteTessIndirectAttempt(const CommandBuffer& buffer, uint64_t cpu_ns);
	// One whose records the CPU reads.
	void NoteTessCpuRecords(CpuRecords reason) { m_tess.cpu_records[static_cast<size_t>(reason)]++; }
	// An image is to be cleared, as its DCC spreads the texel stored at the start of each block.
	void NoteBlockClear(uint64_t address);
	void Print() const;

private:
	struct DepthBias {
		vk::Format     format = vk::Format::eUndefined;
		HW::PolyOffset offset;
		uint64_t       draws = 0;

		[[nodiscard]] std::string Describe() const;
	};
	struct TessStats {
		uint64_t draws                  = 0;
		uint64_t direct_draws           = 0;
		uint64_t indirect_gpu_draws     = 0;
		uint64_t indirect_cpu_draws     = 0;
		std::array<uint64_t, static_cast<size_t>(CpuRecords::Count)> cpu_records {};
		uint64_t patches                = 0;
		uint64_t depth_only_draws       = 0;
		uint64_t color_draws            = 0;
		uint64_t color_depth_draws      = 0;
		uint64_t cpu_ns                 = 0;
		std::array<uint64_t, static_cast<size_t>(TessDropReason::Count)> drops {};
		bool  hos_seen   = false;
		float hos_min_lo = 0.0f;
		float hos_min_hi = 0.0f;
		float hos_max_lo = 0.0f;
		float hos_max_hi = 0.0f;
		std::unordered_set<uint64_t> seen_combos;
	};
	static constexpr size_t MaxBiases = 16;

	void NoteHosTessLevels(const HW::Context& hw);

	RenderContext*         m_context = nullptr;
	std::vector<DepthBias> m_biases;
	size_t                 m_last_bias     = 0; // Of the last draw that is in the list.
	uint64_t               m_other_biases  = 0; // Draws once the list was full.
	uint64_t               m_patches       = 0;
	uint64_t               m_depth_patches = 0; // Of them in passes without a color target.
	uint64_t               m_block_clears  = 0;
	TessStats              m_tess;

	friend struct RenderExecutorTestAccess;
};

// Pages whose buffers were kept for shaders that read by address, as long as nothing changes.
class KeptPages {
public:
	struct State {
		uint64_t buffers  = 0; // BufferCache::PageTableChanges
		uint64_t frame    = 0; // The collector asks for a use in each.
		uint32_t mappings = 0; // LibKernel::Memory::MappingEpoch
		bool operator==(const State&) const = default;
	};
	[[nodiscard]] bool Holds(uint64_t page, const State& state) const noexcept {
		const auto& known = m_known[page % m_known.size()];
		return known.page == page && known.state == state;
	}
	void Note(uint64_t page, const State& state) noexcept { m_known[page % m_known.size()] = {page, state}; }

private:
	struct Known {
		uint64_t page = UINT64_MAX;
		State    state;
	};
	std::array<Known, 256> m_known {};
};

class RenderExecutor {
public:
	explicit RenderExecutor(RenderContext& context)
	    : m_context(context), m_shadow_probes(&context) {
		ImageStamps::Start(m_parallel_draws != 0);
	}
	~RenderExecutor();
	KYTY_CLASS_NO_COPY(RenderExecutor);

	// With missing, a dispatch that has to wait for GPU-written shader inputs may list them there
	// and do nothing. The caller tries again once the host can read them.
	void DispatchDirect(CommandBuffer& buffer, uint32_t thread_group_x, uint32_t thread_group_y,
	                    uint32_t thread_group_z, uint32_t mode, bool async_compute,
	                    std::vector<std::pair<uint64_t, uint64_t>>* missing = nullptr,
	                    NotedDraw* noted = nullptr);
	// False without a dispatch: it counts threads and needs the counts on the CPU.
	bool DispatchIndirect(CommandBuffer& buffer, uint64_t args_addr, uint32_t mode,
	                      bool async_compute,
	                      std::vector<std::pair<uint64_t, uint64_t>>* missing = nullptr);
	[[nodiscard]] bool NeedsCpuThreadCounts(uint64_t shader) const {
		return m_cpu_thread_counts.contains(shader);
	}
	// At the end of a guest frame.
	void EndFrame() {
		m_frame++;
		if (m_parallel_draws == 1) [[unlikely]] TakeTurns();
		if (PassProbe::s_enabled) [[unlikely]] {
			m_pass_probe.EndFrame(m_frame);
		}
	}
	[[nodiscard]] LeaveOut::Stats& GetLeaveOutStats() { return m_leave_out_stats; }
	[[nodiscard]] const ShadowProbes& GetShadowProbes() const { return m_shadow_probes; }
	[[nodiscard]] ShadowProbes&       GetShadowProbes() { return m_shadow_probes; }
	[[nodiscard]] const UpscaleGuard& GetUpscaleGuard() const { return m_upscale_guard; }
	[[nodiscard]] DrawCount&          GetDrawCount() { return m_count; }
	void ProcessPssr(CommandBuffer& buffer, const Pssr::Request& request);

	// Fetches what recording a prepared draw or dispatch of a run will look up. Changes nothing.
	void FetchAhead(const NotedDraw& draw) const;
	// Any thread, while the GPU thread records: fills what PrepareBindings and FindBuffers would find for a
	// stage of a draw or dispatch noted in the draw window, as far as it is known already. Both check that
	// nothing changed since, and do the rest. Touches no image, buffer or guest memory.
	// finishes: also the buffers that are only read. Then all stores before the draw have to be made.
	void LookUpAhead(const ShaderStageRuntime& runtime, uint64_t window, PreparedBindings& prepared,
	                 bool finishes = false) const;
	// gpuBackend.parallelDraws, any thread, after LookUpAhead of all stages: makes the recipe of a noted draw, as far as
	// no other thread is needed for it, and fills its look.
	void MakeRecipe(NotedDraw& draw, DrawStream::Writer& writer) const;
	// The bindings to prepare for a stage: those of LookUpAhead if their images still hold, else own, which
	// keeps the images of a whole stage from one draw to the next.
	[[nodiscard]] PreparedBindings& BindingsOf(const ShaderStageRuntime& stage, PreparedBindings& own) const;
	void PrepareBindings(const ShaderStageRuntime& runtime, PreparedBindings& prepared);
	void                           FindBuffers(std::span<PreparedBindings* const> stages);
	// gpuBackend.repeatDispatches: what a dispatch leaves for the one behind it in its run, see TakesShortWay.
	struct LastDispatch {
		const NotedDraw*        noted    = nullptr; // Null: nothing.
		const PreparedBindings* bindings = nullptr; // Of that.
		uint64_t                module = 0, window = 0, tick = 0;
		uint64_t                table = 0, changes = 0; // BufferCache::PageTableChanges, WriteChanges
	};
	[[nodiscard]] int              RepeatsDispatches() const noexcept { return m_repeat_dispatches; }
	// last: written ranges that are those of that dispatch are only noted again.
	void                           RebindBuffers(PreparedBindings& bindings, const LastDispatch* last = nullptr);
	void                           RebindImages(PreparedBindings& bindings);
	// For g_depth_writer: the view its writes to a depth image go to, or null to bind as usual.
	// FinishDepthWrites, after the dispatch, stores them into the depth image.
	[[nodiscard]] vk::ImageView BindDepthWrites(const ShaderStageRuntime& runtime, uint32_t written);
	void                        FinishDepthWrites();
	void CommitBindings(CommandBuffer& buffer, vk::PipelineBindPoint pipeline_bind_point,
	                    const PipelineCache::Pipeline&     pipeline,
	                    std::span<PreparedBindings* const> bindings);
	// The first half of that: the layouts of the images with their barriers, and the words to push. Returns whether
	// there are any.
	[[nodiscard]] bool SettleBindings(CommandBuffer& buffer, vk::PipelineBindPoint pipeline_bind_point,
	                                  const PipelineCache::Pipeline&     pipeline,
	                                  std::span<PreparedBindings* const> bindings,
	                                  ShaderRecompiler::IR::PushData&    push_data);
	// The same for a draw, with what the other half needs put into the recipe.
	void SettleBindings(CommandBuffer& buffer, const PipelineCache::Pipeline& pipeline,
	                    std::span<PreparedBindings* const> bindings, DrawRecipe& recipe);
	// Any thread: puts the descriptors of finished bindings into the recipe.
	void FillInfos(std::span<PreparedBindings* const> bindings, DrawRecipe& recipe) const;
	// Any thread, for MakeRecipe: what PrepareBindings and RebindBuffers do for a stage that LookUpAhead looked up.
	// False if something is not known or has no room, which is then in the look.
	[[nodiscard]] bool FinishStage(const ShaderStageRuntime& runtime, const HW::Context& registers, DrawRanges& ranges,
	                               PreparedBindings& found, AheadRecipe& ahead, DrawLook& look) const;
	// Without CommandRecorder::BuildAndBindSet: the writes of all stages into `set`, in m_descriptor_writes.
	// They point into the bindings, m_descriptor_images and address_buffers.
	std::span<const vk::WriteDescriptorSet>
	DescribeWrites(std::span<PreparedBindings* const> bindings, vk::DescriptorSet set,
	               std::array<vk::DescriptorBufferInfo, 2>& address_buffers);
	// Why a descriptor was bound as null.
	struct Refusal {
		Common::CheckFailed check;
		// It describes a texture, but not one that can be made or used here.
		bool unsupported = false;
	};
	// A descriptor that cannot be bound binds null and leaves the reason in RefusedBy. The description
	// stays in the result if another image at the address may change that.
	[[nodiscard]] TextureBinding ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
	                                            const ShaderRecompiler::IR::DescriptorValue& value,
	                                            bool stencil_clear = false);
	[[nodiscard]] const std::optional<Refusal>& RefusedBy() const { return m_refused; }
	static constexpr uint64_t HugeTextureBytes = 256ull << 20u;
	// Whether the last ResolveTexture was given a descriptor of more than that, whatever it bound of it.
	[[nodiscard]] bool IsHuge() const { return m_described_bytes > HugeTextureBytes; }
	// Of a texture in a table that the last ResolveTexture bound as null, as its memory is not mapped: all its bytes, and
	// those down to the finest level that the descriptor's MinLod allows. Else 0.
	struct TextureBytes {
		uint64_t all = 0, needed = 0;
	};
	[[nodiscard]] TextureBytes UnmappedBytes() const noexcept { return m_unmapped_bytes; }
	// Once per descriptor.
	void ReportHugeTexture(std::string_view place, std::string_view reader,
	                       const ShaderRecompiler::IR::DescriptorValue& value,
	                       const TextureBinding&                        binding) const;

	// False, with nothing drawn, when the draw's indirect records or instance count need the CPU.
	// noted is what other threads may have prepared of the draw.
	bool DrawIndex(CommandBuffer& buffer, const DrawIndexArgs& args, NotedDraw* noted = nullptr);
	bool DrawAuto(CommandBuffer& buffer, const DrawAutoArgs& args, NotedDraw* noted = nullptr);
	// Whether the next draw with buffer's current registers ends the open render pass and begins another.
	// Returns false when no pass is open, targets are not yet known, or only non-attachment state changed.
	[[nodiscard]] bool ChangesPass(const CommandBuffer& buffer, const NotedDraw* noted = nullptr) const noexcept;

private:

	struct GraphicsBindings {
		std::array<PreparedBindings, 3> vertex;
		PreparedBindings                pixel;
	};

	void PrepareGraphicsBindings(std::span<PreparedBindings* const> stages, DrawTargets& targets);
	// KYTY_LOOK_AHEAD=2: looks up again what LookUpAhead found and the draw or dispatch is about to use.
	void CheckAhead(const ShaderStageRuntime& runtime, const PreparedBindings& prepared);
	void ResolveRenderColorTarget(CommandBuffer& buffer, RenderColorInfo& target,
	                              uint32_t render_target_slot, bool ignore_target_mask = false,
	                              bool exact_format = false);
	void ResolveRenderDepthTarget(CommandBuffer& buffer, RenderDepthInfo& target);
	[[nodiscard]] bool DepthStencilCopy(CommandBuffer& buffer);
	[[nodiscard]] bool CopyDepthToColor(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                    const DrawEmitInfo& emit, const DrawRenderState& state);
	[[nodiscard]] bool PrepareDrawRenderState(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                          DrawRenderState& state, NotedDraw* noted);
	void               ExecutePreparedDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                       const DrawRenderState& state, const DrawEmitInfo& emit,
	                                       const DrawIndexBufferSource& index_source);
	// Whether the draw at hand, whose pass is chosen, can be recorded from a recipe and so by any thread. The others
	// change something between the draws or count on their order.
	[[nodiscard]] DrawCount::Stay WhyStays(const CommandBuffer& buffer, const DrawRenderState& state,
	                                       const DrawEmitInfo& emit, const DrawIndexBufferSource& index_source,
	                                       uint32_t vertex_buffers, const PipelineCache::Pipeline& pipeline,
	                                       std::span<PreparedBindings* const> stages) const;
	// Gives the scheduler's dynamic state the values of this draw.
	void SettleDynamicState(const CommandBuffer& buffer, const ShaderVertexInputInfo& last_stage, bool same_registers,
	                        vk::ImageAspectFlags feedback_aspects);
	// Records the draw from the recipe that a draw thread made, if the short test holds. Else false, and the draw goes
	// the usual way.
	[[nodiscard]] bool              DrawFromRecipe(CommandBuffer& buffer, NotedDraw* noted, const DrawCallInfo& draw);
	// Temporary, for measuring, between two frames: with KYTY_TURNS=1 draws take recipes for 20 s, then none does for
	// 20 s and each goes as with parallelDraws=0, and so on. The draw threads go on making them.
	void                            TakeTurns();
	// Whether nothing is left to be settled for the draw but single ranges (DirtyRange), or what may be. Only compares,
	// but behind a draw of the usual way it does what ContinuesPass does.
	[[nodiscard]] DrawCount::Doubt  ShortTest(const CommandBuffer& buffer, NotedDraw* noted);
	// The part of that for a draw whose shaders choose from all images: why there is something to do for the image heap,
	// or No. Then the recipe has the words that say where the slots of its tables are.
	[[nodiscard]] DrawCount::Loud   AskHeap(NotedDraw& noted);
	// For parallelDraws=2, before a draw and once one that moves is settled.
	void                            BeginCount(const CommandBuffer& buffer, NotedDraw* noted);
	void                            CheckCount(const CommandBuffer& buffer, const DrawRenderState& state,
	                                           std::span<PreparedBindings* const> stages);
	// For the same: counts and logs a wrong answer. And finds one if the tables of a draw that passed do not hold, as
	// the card wrote words of them.
	void                            TellWrong(DrawCount::Wrong wrong, const std::string& what, const DrawRenderState& state);
	void                            FindCardWords(const NotedDraw& noted);
	// How the recipe made ahead differs from m_recipe, or nothing. stored: set if the game stored to bytes of it since.
	[[nodiscard]] std::string       CompareRecipes(const NotedDraw& noted, std::span<PreparedBindings* const> stages,
	                                               bool& stored) const;
	[[nodiscard]] RenderState AcquireRenderTargets(CommandBuffer& buffer, RenderColorInfo* colors,
	                                               uint32_t color_count, RenderDepthInfo& depth,
	                                               vk::ImageAspectFlags& feedback_aspects,
	                                               std::span<PreparedBindings* const> stages = {});
	[[nodiscard]] bool        ResolveColorTargets(CommandBuffer& buffer);
	[[nodiscard]] bool        ConsumeMetadataColorOperation(CommandBuffer& buffer);
	void                      BindImage(ImageId id, bool storage);
	void                      BindRenderTarget(ImageId id);
	// Whether the registers of the targets are those of the last draw, or differ only in masks and references of the
	// stencil test that go into the dynamic state.
	[[nodiscard]] bool        SameTargetRegisters(const HW::Context& hw, uint32_t mrt_mask) const;
	// Whether m_targets, found for the last draw, are the targets of this one; binds them if so.
	[[nodiscard]] bool        KeepTargets(const HW::Context& hw, uint32_t mrt_mask);
	// The part of that for what goes into the dynamic state.
	void                      KeepStencilMasks(const HW::Context& hw);
	void                      RememberTargets(const HW::Context& hw, uint32_t mrt_mask, bool has_ps);
	// Whether an indirect draw can be left out: the host can read its records, none has vertices and
	// instances, and all that recording it would do besides was done for the last draw.
	[[nodiscard]] bool        DrawsNothing(const CommandBuffer& buffer, const DrawIndirectArgs& records,
	                                       bool indexed);
	// Whether the last draw's pass goes on, so that AcquireRenderTargets would change nothing and
	// give m_pass.rendering again; accesses the images as it does if so. plane: see TargetsHold.
	[[nodiscard]] bool        ContinuesPass(const CommandBuffer& buffer, ImageId* plane = nullptr);
	// The part of that which looks at the images. The lock of the texture cache is held. plane: gets the stencil
	// plane that the draw uses with its depth target, if any.
	[[nodiscard]] bool        TargetsHold(ImageId& plane) const;
	void                      ResetBindings();
	// Whether to leave out the draw that is recorded but for its draw command, as its pipeline is not
	// ready. If not, the pipeline is built before those of draws that are.
	[[nodiscard]] bool        LeavesOut(const CommandBuffer& buffer, const DrawCallInfo& draw,
	                                    const DrawRenderState& state, const DrawEmitInfo& emit,
	                                    PipelineCache::Pipeline& pipeline, bool writes_buffers);
	[[nodiscard]] bool        TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
	                                                     const CommandBuffer&          buffer);
	[[nodiscard]] bool TryConsumeComputeFill(const ShaderComputeInputInfo& input,
	                                        CommandBuffer& command, uint32_t group_x,
	                                        uint32_t group_y, uint32_t group_z, uint32_t mode);
	// Whether all that the last dispatch did for its buffers still holds, and at most one range of this one is
	// another. Changes nothing but the counts.
	[[nodiscard]] bool        TakesShortWay(const LastDispatch& last, const ShaderComputeInputInfo& input,
	                                        const PreparedBindings& bindings, const NotedDraw* noted) const;
	[[nodiscard]] bool        Upscale(vk::CommandBuffer command, const Pssr::Request& request,
	                                  Dlss::Inputs& inputs);
	// Upscales with DLSS or FSR; PSSR falls back to linear scaling. False if nothing was written.
	bool RecordUpscale(CommandBuffer& buffer, const Pssr::Request& request, bool pssr);
	// Gives frame generation what the game's FSR3 is given for this frame.
	void PrepareFrameGeneration(CommandBuffer& buffer, const Pssr::Request& request,
	                            const float (&device_to_view_depth)[4], float meters);
	// After a draw: gives frame generation the picture before the game's UI.
	void NoteFrameGenerationPass(const ShaderStageRuntime& pixel);
	// True when DLSS (--fsr3-to-dlss) or AMD's FSR library (upscaling.fsr.enabled) takes the place of this
	// dispatch of the game's FSR3.
	[[nodiscard]] bool        ReplaceFsr3(const ShaderComputeInputInfo& input, CommandBuffer& buffer);
	// For a pass that is left out: looks up the integer images it only reads. The game clears FSR3's before each
	// run, and without an image that would be a fill of 14.7 MB of guest memory by the GPU thread.
	void KeepClearedInputs(const ShaderStageRuntime& stage);

	// A null feature is one the upscaler refused or failed.
	struct UpscalerContext {
		uint64_t                           context;
		Dlss::Creation                     creation;
		std::unique_ptr<Upscaler::Feature> feature;
	};

	// GET_LOD_STATS counters since their last reset. With --lod-stats a bound T# with counting
	// enabled counts as sampled at its BASE_LEVEL, clamped when its MIN_LOD lies above that level.
	struct MipStatsCounter {
		uint8_t finest_level = 15; // no samples
		bool    clamped      = false;
		bool    unclamped    = false;
	};

	RenderContext&                        m_context;
	const int                             m_parallel_draws = g_parallel_draws;
	bool                                  m_recipes_turn   = true; // See TakeTurns.
	const int                             m_repeat_dispatches = g_repeat_dispatches;
	LastDispatch                          m_last_dispatch;
	DrawRecipe                            m_recipe; // Of the draw at hand.
	DrawCount                             m_count;
	bool                                  m_lod_stats = Config::LodStatsEnabled();
	GraphicsBindings                     m_graphics_bindings;
	// What the targets of a draw are resolved from. The colors are those in mrt_mask.
	struct TargetRegisters {
		bool                                                       known       = false;
		uint32_t                                                   mrt_mask    = 0;
		uint32_t                                                   target_mask = 0;
		uint32_t                                                   shader_mask = 0;
		bool                                                       had_ps      = false;
		std::array<HW::RenderTarget, RENDER_COLOR_ATTACHMENTS_MAX> colors;
		HW::DepthRenderTarget                                      depth;
		HW::RenderControl                                          render_control;
		HW::DepthControl                                           depth_control;
		HW::StencilControl                                         stencil_control;
		HW::StencilMask                                            stencil_mask;
		float                                                      depth_clear_value   = 0.0f;
		uint8_t                                                    stencil_clear_value = 0;
	};
	// The pass of the last draw. No number if a shader samples one of its targets.
	struct TargetPass {
		uint64_t    number = 0;
		uint64_t    epoch  = 0; // ResolveCache::Epoch
		bool        plain  = false;
		RenderState rendering;
	};

	void CreateThreadCounts();
	// Records the conversion of the thread counts at args, guest address args_addr, into m_thread_counts.
	void ConvertThreadCounts(CommandBuffer& buffer, vk::DeviceAddress args, uint64_t args_addr,
	                         const ShaderComputeInputInfo& input);

	// The current draw's targets; PrepareDrawRenderState resolves them if they changed.
	DrawTargets                           m_targets;
	TargetRegisters                       m_target_registers;
	uint32_t                              m_loaded_colors  = 0; // By AcquireRenderTargets, from memory. By index.
	uint64_t                              m_target_changes = 0; // Counts RememberTargets.
	uint64_t                              m_draw_context   = 0; // NotedDraw::context_number, or 0.
	// What the last draw took its fixed state from, besides its pipeline's own sources.
	struct FixedState {
		uint64_t                context = 0, targets = 0;
		uint64_t                last_stage = 0; // Id of the module.
		Prospero::PrimitiveType primitive {};
		uint32_t                width = 0, height = 0;

		bool operator==(const FixedState&) const = default;
	};
	FixedState                            m_fixed_state;
	TargetPass                            m_pass;
	// For ShortTest: the targets were found ready for the open pass, and hold as long as no image gets a later stamp.
	struct HeldTargets {
		bool     known = false; // No draw went the usual way since.
		uint64_t count = 0;     // ImageStamps::Count
		uint64_t frame = 0;     // Of the texture cache, which asks for a use in each.
		ImageId  plane;         // The stencil plane that belongs to the depth target, if any.
	};
	HeldTargets                           m_held;
	uint64_t                              m_frame      = 0;
	LeaveOut::Stats                       m_leave_out_stats;
	ShadowProbes                          m_shadow_probes;
	PreparedBindings                     m_compute_bindings;
	KeptPages                            m_kept_pages;
	std::vector<ImageId>                  m_bound_images;
	ImageId                               m_depth_writes; // The depth image BindDepthWrites is for.
	std::optional<Refusal>                m_refused;      // Of the last ResolveTexture.
	uint64_t                              m_described_bytes = 0; // To the last ResolveTexture.
	TextureBytes                          m_unmapped_bytes;
	std::string_view                      m_draw_kind       = "draw"; // For reports.
	// Descriptors that describe no texture, by their hash. The words alone decide that, so they stay so.
	struct KnownRefusal {
		ShaderRecompiler::IR::ImageResource   resource;
		ShaderRecompiler::IR::DescriptorValue value;
		Common::CheckFailed                   check;
	};
	std::unordered_map<uint64_t, KnownRefusal> m_known_refusals;
	std::vector<vk::DescriptorImageInfo>  m_descriptor_images;
	std::vector<vk::WriteDescriptorSet>   m_descriptor_writes;
	vk::DescriptorSetLayout               m_pssr_descriptor_layout = nullptr;
	vk::PipelineLayout                    m_pssr_pipeline_layout   = nullptr;
	vk::Pipeline                          m_pssr_pipeline          = nullptr;
	vk::PipelineLayout                    m_thread_counts_layout   = nullptr;
	vk::Pipeline                          m_thread_counts_pipeline = nullptr;
	// Group and thread counts of the indirect dispatch being recorded (gpu_thread_counts.comp).
	std::unique_ptr<Buffer>               m_thread_counts;
	uint32_t                              m_thread_counts_offset = 0; // Of the last conversion.
	// Shaders by address whose thread counts have to be read by the CPU.
	std::unordered_set<uint64_t>          m_cpu_thread_counts;
	std::vector<UpscalerContext>          m_upscaler_contexts;
	UpscaleGuard                          m_upscale_guard;
	PassProbe                             m_pass_probe {m_context};
#ifdef KYTY_DEBUG_VALID_BUILD
	TreeCheck                             m_tree_check {m_context};
#endif
	// Of the FSR3 frame being recorded; its images are what the game passed in.
	std::optional<Pssr::Request>          m_fsr3_request;
	float                                 m_fsr3_pre_exposure = 1.0f;
	bool                                  m_fsr3_replaced     = false; // in the last FSR3 frame
	std::array<uint64_t, 3>               m_fsr_ticks {}; // Of the last three calls that upscaled.
	uint64_t                              m_fsr_calls         = 0;
	std::array<MipStatsCounter, 256>      m_mip_stats {};

	friend class CommandProcessor;
	friend struct RenderExecutorTestAccess;
};

// The group counts of a direct dispatch, which may count threads.
void SetDispatchCounts(ShaderComputeInputInfo& input, const HW::ComputeShaderInfo& regs,
                       const uint32_t (&counts)[3], uint32_t mode);

[[nodiscard]] bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                                            uint32_t group_y, uint32_t group_z, uint32_t mode,
                                            ShaderBufferResource& descriptor,
                                            uint32_t& packed_clear, uint64_t& size);

} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_ */
