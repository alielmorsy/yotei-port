#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIMER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIMER_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cardClock.h"
#include "graphics/host_gpu/renderer/frameChain.h"
#include "graphics/host_gpu/renderer/gpuProfile.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler;

// Times submissions on both queues of the card, for the statistics. More detail comes with a mode:
// - Groups (gpuBackend.gpuProfileGroups, or KYTY_GPU_PROFILE=2) leaves the overlap of dispatches on and times
//   what lies between two barriers. Now and then a list of these groups goes to stderr, too.
// - Serial (KYTY_GPU_PROFILE=1) times each draw and dispatch alone, all on the graphics queue. A span runs from
//   the end of everything before it to its own end.
// Both add up to the busy time and print sums over some seconds, see GpuProfile.
class GpuTimer {
public:
	using Queue = GpuProfile::Queue;
	enum class Mode : uint8_t { Submissions, Serial, Groups };
	// Work recorded between spans; without any, the time went to barriers and waiting.
	enum Work : uint32_t {
		BufferCopy    = 1,
		ImageUpload   = 2, // Detiling included.
		ImageReadback = 4,
		ImageCopy     = 8,
		Clear         = 16,
		RayTracing    = 32,
	};
	static void Note(Work work) {
		if (s_groups != nullptr) [[unlikely]] {
			s_groups->NoteGroup();
		}
		s_between |= work;
	}
	[[nodiscard]] static bool TimesGroups() { return s_groups != nullptr; }
	// Text for the next group, or for the open one of copies.
	static void Describe(std::string_view text) { s_detail += text; }
	// An image barrier parts dispatches that could overlap otherwise.
	static void NoteImageBarrier() { s_parted = true; }
	// What put a barrier after the dispatches so far.
	static void NoteBarrier(PerfDiag::ComputeBarrier cause) { s_cause = cause; }

	explicit GpuTimer(CommandScheduler& scheduler);
	~GpuTimer();
	KYTY_CLASS_NO_COPY(GpuTimer);

	// Read by each new timer. Tests assign it before they make one.
	[[nodiscard]] static Mode& Setting();
	[[nodiscard]] static bool  ProfileEnabled() { return Setting() == Mode::Serial; }
	// Whether the buffers of the running submission are timed.
	[[nodiscard]] bool        Timing() const noexcept { return Graphics().open; }
	void                      BeginBuffer();
	// waits: the submission waits for the compute queue. pass_change: submitted at a change of render pass.
	void                      EndBuffer(bool waits = false, bool pass_change = false);
	// The same around a buffer of the compute queue, which belongs to the tick. 0: it is not submitted.
	void                      BeginAsync(vk::CommandBuffer command);
	void                      EndAsync(vk::CommandBuffer command, uint64_t tick);
	// Around a draw or dispatch. Returns the span for EndSpan, or 0 when it is not timed by itself.
	// For groups: number is the dispatch's workgroups (0: not known) or the draw's pass, and joins
	// tells that no barrier lies before a dispatch.
	[[nodiscard]] uint32_t BeginSpan(uint64_t shader, bool compute, uint64_t number = 0, bool joins = false,
	                                 Queue queue = Queue::Graphics) {
		if (!m_spans_wanted) [[likely]] {
			return 0;
		}
		return OpenSpan(shader, compute, number, joins, queue);
	}
	void EndSpan(uint32_t span, Queue queue = Queue::Graphics) {
		if (m_spans_wanted) [[unlikely]] {
			CloseSpan(span, queue);
		}
	}
	// Around a draw with patches, inside its pass. While groups are timed it counts what the stages do. Returns
	// the query for EndPatches, or NoQuery. in_query: an occlusion query is open, and no second one can be, so
	// that the pixels that were written are not counted. loads: also for a draw without patches whose targets
	// were filled from memory just before.
	static constexpr uint32_t NoQuery = UINT32_MAX;
	[[nodiscard]] uint32_t    BeginPatches(vk::CommandBuffer command, uint64_t shader, bool in_query,
	                                       std::vector<GpuProfile::TargetLoad> loads = {});
	void                      EndPatches(vk::CommandBuffer command, uint32_t query);
	// Whether the guest gets the card's times (gpuBackend.trueCardTimes). Read by each new timer.
	[[nodiscard]] static bool& TrueTimes();
	// The value of a time stamp that the guest's graphics queue stores at `now`, see CardClock: with TrueTimes
	// off just that. Also marks the place in the buffer; a timestamp may lie within a pass.
	[[nodiscard]] uint64_t GuestStamp(uint64_t address, uint64_t now);
	// A draw is recorded with this pixel shader and a viewport of these scales, see CardClock.
	void NoteDraw(uint64_t pixel_shader, float xscale, float yscale) {
		if (m_true_times) {
			m_clock.NoteDraw(pixel_shader, {std::abs(xscale) * 2.0f, std::abs(yscale) * 2.0f});
		}
	}
	void                   EndGuestFrame() { m_clock.EndFrame(); }
	// The list that begins now follows the heights: with what is recorded from here on.
	void NoteChain(const FrameChain& chain) {
		auto& block = Graphics().Next();
		(Graphics().open && block.spans.size() == 1 ? block.chain : m_next_chain) = chain;
	}
	// What is recorded on the graphics queue from now on is of a list of the guest's compute queues, or not.
	void                   BeginGuestList(bool compute);
	[[nodiscard]] CardClock& GuestClock() noexcept { return m_clock; }
	// What earlier stamps should hold instead.
	[[nodiscard]] std::vector<CardClock::Correction> TakeCorrections(uint64_t now);
	// Whether the device has pipelineStatisticsQuery and occlusionQueryPrecise on. Set when it is made, and only
	// for Mode::Groups.
	inline static bool s_counts_stages = false;
	// The time the card has worked since the start, as far as it is known.
	[[nodiscard]] double CardBusyMs();
	// Prints what finished since the last call.
	void                 Print(FILE* out, double seconds, uint64_t frames);
	// The sums so far, also before Print shows them.
	[[nodiscard]] const GpuProfile& Profile() const noexcept { return m_profile; }

private:
	static constexpr uint32_t Blocks      = 512;
	static constexpr uint32_t AsyncBlocks = 64;
	static constexpr uint32_t SpansPerRun = 1024; // Including the submission's own span.
	static constexpr uint32_t PatchDraws  = 64;   // Counted per block; those past it are not.
	// Of the guest's stamps and of changes between its graphics and compute lists. Stamps past it keep what they
	// got, and the time after changes past it counts for the list before, up to the next block.
	static constexpr uint32_t MarksPerBlock = 64;
	static constexpr uint64_t ToGraphics = UINT64_MAX, ToCompute = UINT64_MAX - 1u; // Instead of a stamp's number.

	using Spent = std::array<uint64_t, static_cast<size_t>(PerfDiag::GpuThreadTime::Count)>;
	static_assert(std::tuple_size_v<Spent> == std::tuple_size_v<decltype(GapBooking {}.spent)>);
	static constexpr size_t MaxPendingGaps = 16384;
	// Nanoseconds of PerfDiag::Stats::gpu_thread_ns.
	static Spent         SpentNs();
	[[nodiscard]] double BusyMs() const;
	[[nodiscard]] double MsPerTick() const;

	struct Span {
		uint32_t between = 0; // Work since the span before; of the submission: after its last span.
		bool     compute = false;
		std::vector<GpuProfile::Use> uses; // In order. Empty for a group of copies.
		uint32_t                     queue = 0; // The guest's.
		std::string                  detail;
		PerfDiag::ComputeBarrier     cause = PerfDiag::ComputeBarrier::Count; // Of the barrier before it.
		std::string                  marker; // The guest's, with KYTY_GUEST_MARKERS.
	};
	struct PatchDraw {
		uint64_t           shader        = 0;
		bool               counts_writes = false;
		GpuProfile::Extent area;
		std::vector<GpuProfile::TargetLoad> loads; // Not empty: counted for these, not as patches.
	};
	struct Block {
		uint64_t                   tick        = 0; // 0 while its queries are unused.
		bool                       waits       = false;
		bool                       pass_change = false;
		// Non-recording GPU-thread spans ended between the previous EndBuffer and this EndBuffer.
		std::vector<GpuThreadSpan> thread_spans;
		std::vector<Span>          spans; // The first is the submission's own.
		std::vector<PatchDraw> patch_draws; // By query in m_patch_pool and m_written_pool.
		std::vector<uint64_t>  marks;       // Numbers of CardClock's stamps or a change, by query in m_mark_pool.
		bool                   compute = false; // Begins within a list of a guest compute queue.
		double                 submitted = 0;   // FrameChain::Now.
		FrameChain             chain;
	};
	// Of one queue. A block's queries are the begin and end of its spans; with groups the begin and end of the
	// submission, then the begins of the groups.
	struct Lane {
		vk::QueryPool      pool = nullptr;
		std::vector<Block> blocks; // On the heap, as tests keep whole renderers on their stack.
		uint32_t           next = 0, oldest = 0;
		bool               open = false;

		[[nodiscard]] Block& Next() { return blocks[next]; }
		[[nodiscard]] Block& Oldest() { return blocks[oldest]; }
		void                 Advance() { next = (next + 1) % static_cast<uint32_t>(blocks.size()); }
		void                 DropOldest() {
			Oldest().tick = 0;
			oldest        = (oldest + 1) % static_cast<uint32_t>(blocks.size());
		}
	};
	inline static thread_local uint32_t  s_between = 0;
	inline static thread_local GpuTimer* s_groups  = nullptr; // While it times groups in a buffer.
	inline static thread_local PerfDiag::ComputeBarrier s_cause = PerfDiag::ComputeBarrier::Count;

	inline static thread_local bool        s_parted = false;
	inline static thread_local std::string s_detail;

	[[nodiscard]] Lane&       Graphics() noexcept { return m_lanes[0]; }
	[[nodiscard]] const Lane& Graphics() const noexcept { return m_lanes[0]; }
	[[nodiscard]] Lane&       Compute() noexcept { return m_lanes[1]; }
	[[nodiscard]] Lane&       Of(Queue queue) noexcept { return m_lanes[static_cast<size_t>(queue)]; }
	[[nodiscard]] vk::CommandBuffer Buffer(Queue queue) const;
	// False if the queue of the family cannot be timed.
	bool     CreatePool(Lane& lane, uint32_t family, uint32_t blocks);
	void     StartBlock(Lane& lane, vk::CommandBuffer command);
	[[nodiscard]] uint32_t FirstQuery(uint32_t block) const { return block * m_spans * 2; }
	uint32_t OpenSpan(uint64_t shader, bool compute, uint64_t number, bool joins, Queue queue);
	void     CloseSpan(uint32_t span, Queue queue);
	void     NoteGroup();
	void     BeginGroup(Queue queue, uint64_t shader, bool compute, uint64_t number);
	void     ListGroups(const Block& block, const std::vector<uint64_t>& times) const;

	// The times of the lane's oldest block.
	void ReadTimes(Lane& lane, std::vector<uint64_t>& times) const;
	void Collect();
	void CollectPatches();
	void CollectChain(const std::vector<uint64_t>& times, uint64_t idle_since);
	// begin: since when the card works on the oldest block alone.
	void CollectMarks(uint64_t begin, uint64_t end);
	void WriteMark(uint64_t mark);
	[[nodiscard]] uint64_t GuestTicks(uint64_t device_ticks) const;
	void CollectAsync(const Block& block, uint64_t begin, uint64_t end, uint64_t idle_since);
	// Adds the spans of a block to the profile. done: until when the queue's time is counted already.
	void CollectSpans(Queue queue, const Block& block, const std::vector<uint64_t>& times, uint64_t done);
	void PrintAsync(FILE* out, double frames);

	CommandScheduler&   m_scheduler;
	const Mode          m_mode;
	const bool          m_labels;       // Names each draw and dispatch by shader hash for Nsight Graphics.
	const bool          m_spans_wanted; // Labels, or a mode that times more than submissions.
	std::array<Lane, 2> m_lanes;
	vk::QueryPool       m_patch_pool   = nullptr; // Of the graphics lane, PatchDraws per block.
	vk::QueryPool       m_written_pool = nullptr; // The same. Occlusion queries.
	vk::QueryPool       m_mark_pool    = nullptr; // The same, MarksPerBlock per block.
	const bool          m_true_times;
	CardClock           m_clock;
	GraphicsWork        m_work {CardClock::CountsComputeLists}; // In device ticks.
	size_t              m_open_marks = 0;    // Not measured yet.
	bool                m_new_marks = false; // Measured since TakeCorrections.
	uint32_t            m_spans = 0; // Per block; 0 before the first use.
	GpuProfile          m_profile;
	uint64_t            m_last_end = 0;
	uint64_t            m_busy     = 0; // Device ticks.
	uint32_t            m_prints = 0, m_listed = 0; // Statistics so far; buffers listed since.
	double              m_busy_printed_ms = 0; // Of both queues, already printed.
	struct PendingGap {
		GapInput input;
		size_t   span_first = 0;
		size_t   span_count = 0;
	};
	// The time the graphics queue had no work, in milliseconds.
	double                                       m_gap_compute = 0, m_gap_recorded = 0, m_gap_handover = 0;
	std::array<double, std::tuple_size_v<Spent>> m_gap_spent {};
	uint64_t                                     m_gaps = 0;
	Spent                                        m_spent_printed {};
	double                                       m_host_offset = std::numeric_limits<double>::lowest();
	double                                       m_pass_change_lead_sum = 0.0;
	uint64_t                                     m_pass_change_measured = 0;
	std::vector<PendingGap>                      m_pending_gaps;
	std::vector<GpuThreadSpan>                   m_pending_spans;
	// Of the compute queue, in device ticks: its busy time, that beside graphics work, the time from the end of
	// what a buffer waits for to its begin, and the time the graphics queue stood still for it.
	bool                                       m_async_untimed = false;
	std::vector<std::pair<uint64_t, uint64_t>> m_async_spans; // That later graphics work may overlap.
	uint64_t m_async_busy = 0, m_async_beside = 0, m_async_change = 0, m_async_waited = 0;
	FrameChain          m_next_chain;
	FrameChainSums      m_chain_sums;
	double              m_heights_done = 0;    // On the card's clock, in milliseconds.
	std::array<bool, 2> m_pass_due {};         // FrameChain::Passes not seen since the last such list.
	uint64_t m_buffers = 0;
	uint64_t m_skipped = 0;
	uint64_t m_untimed = 0; // Draws and dispatches past SpansPerRun.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUTIMER_H_
