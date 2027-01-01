#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PERFDIAG_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PERFDIAG_H_

#include "common/common.h"
#include "common/longFrames.h"
#include "graphics/host_gpu/renderer/frameChain.h"
#include "graphics/host_gpu/renderer/gapBooking.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace Libs::Graphics::PerfDiag {

// What an upload of guest memory into cached buffers is for.
enum class UploadFor : uint8_t {
	Sync,    // Shaders that read by address: all pages stored to.
	Binding, // A buffer that is bound.
	Stores,  // Bytes stored beside or over GPU-written ones.
	Count
};

enum class WaitReason : uint8_t {
	Unknown = 0,
	PriorityThread,
	Finish,
	ReadbackSrt,
	ReadbackImageHeap,
	ReadbackLdsIndirect,
	ReadbackGuestFault,
	ReadbackGuestWrite,
	ReadbackMetadata,
	ReadbackOther,
	BufferGc,
	FaultManager,
	StreamWrap,
	WriteBackWait,
	ReadGuestMemory,
	SrtWalkerFault,
	GuestOffGpuThread,
	GuestCopyOffGpuThread,
	CommandProcessorRead,
	HotPageCopy,
	OcclusionQuery,
	RayTracingArea,
	CommandPool,
	ImageHeapFull,
	Present,
	Upscaler,
	Count
};

inline constexpr const char* WaitReasonName(WaitReason r) noexcept {
	switch (r) {
		case WaitReason::Unknown: return "Unknown";
		case WaitReason::PriorityThread: return "PriorityThread";
		case WaitReason::Finish: return "Finish";
		case WaitReason::ReadbackSrt: return "ReadbackSrt";
		case WaitReason::ReadbackImageHeap: return "ReadbackImageHeap";
		case WaitReason::ReadbackLdsIndirect: return "ReadbackLdsIndirect";
		case WaitReason::ReadbackGuestFault: return "ReadbackGuestFault";
		case WaitReason::ReadbackGuestWrite: return "ReadbackGuestWrite";
		case WaitReason::ReadbackMetadata: return "ReadbackMetadata";
		case WaitReason::ReadbackOther: return "ReadbackOther";
		case WaitReason::BufferGc: return "BufferGc";
		case WaitReason::FaultManager: return "FaultManager";
		case WaitReason::StreamWrap: return "StreamWrap";
		case WaitReason::WriteBackWait: return "WriteBackWait";
		case WaitReason::ReadGuestMemory: return "ReadGuestMemory";
		case WaitReason::SrtWalkerFault: return "SrtWalkerFault";
		case WaitReason::GuestOffGpuThread: return "GuestOffGpuThread";
		case WaitReason::GuestCopyOffGpuThread: return "GuestCopyOffGpu";
		case WaitReason::CommandProcessorRead: return "CommandProcRead";
		case WaitReason::HotPageCopy: return "HotPageCopy";
		case WaitReason::OcclusionQuery: return "OcclusionQuery";
		case WaitReason::RayTracingArea: return "RayTracingArea";
		case WaitReason::CommandPool: return "CommandPool";
		case WaitReason::ImageHeapFull: return "ImageHeapFull";
		case WaitReason::Present: return "Present";
		case WaitReason::Upscaler: return "Upscaler";
		case WaitReason::Count: break;
	}
	return "?";
}

inline constexpr size_t kReasonCount = static_cast<size_t>(WaitReason::Count);

// How a buffer readback reached its bytes.
enum class ReadbackPath : uint8_t {
	TransferReady,   // The writes had finished: a copy-queue copy only.
	TransferPending, // The GPU thread waited for the submission that wrote them.
	Deferred,        // Another thread waited for that submission and its copy.
	GuestTransfer,   // Another thread waited for the copy of finished writes.
	Drain,           // Written by commands still being recorded: submit and wait for all of it.
	Count
};

inline constexpr size_t kPathCount = static_cast<size_t>(ReadbackPath::Count);

// Why the dispatches recorded so far got a barrier.
enum class ComputeBarrier : uint8_t {
	Access,  // The next dispatch's descriptors conflict with theirs.
	Address, // One side writes, the other reads guest memory by address.
	Gds,     // Both use GDS.
	Writer,  // The next one writes and needs the barrier from all stages first.
	Alone,   // One of the two never overlaps, see DescribeAccess.
	Upload,  // Bytes the CPU wrote are copied.
	Command, // A draw or another command follows.
	Submit,  // The command buffer ends.
	Count
};

inline constexpr std::array<const char*, static_cast<size_t>(ComputeBarrier::Count)>
    kComputeBarrierNames {"access", "address", "gds",     "writer",
                          "alone",  "upload",  "command", "submit"};

// Why dispatches that only PFP_SYNC_ME or an indirect dispatch parts stay in order with KYTY_DISPATCH_ORDER=1.
enum class SoftOrder : uint8_t {
	None,    // They do not.
	Bytes,   // A descriptor of one writes bytes of a descriptor of the other, or the indirect arguments.
	Images,  // One reads an image that only the other writes.
	Heap,    // One may read any image, and the other writes one.
	Address, // One reads by address, and the other writes bytes.
	Gds,     // Both use GDS.
	Count
};

inline constexpr std::array<const char*, static_cast<size_t>(SoftOrder::Count)>
    kSoftOrderNames {"none", "bytes", "images", "image heap", "reads by address", "GDS"};

// Why the graphics queue waited for the compute queue (KYTY_ASYNC_COMPUTE).
enum class AsyncWait : uint8_t {
	Table, // A buffer enters or leaves the page table, or takes over another's bytes.
	Queue, // The same guest queue goes on with other GPU work.
	Copy,  // A copy back on the graphics queue.
	Count
};

// Why a list of the guest's compute queues stayed on the graphics queue, see ComputeRuns.
enum class ComputeStay : uint8_t {
	None,       // It moved.
	Images,     // Samples or stores to an image, or uses the image heap.
	Gds,        // GDS, or the order of its waves.
	Memory,     // Stores by address, ray queries, or shared memory in a buffer.
	Fill,       // Taken as a clear or fill, or writes the metadata of an image.
	Indirect,   // Its group counts are in memory.
	Unproven,   // It could, but its queue has not sent enough such lists yet.
	OtherQueue, // Dispatches of another guest queue are not done, and one queue's order is kept at a time.
	Count
};

inline constexpr std::array<const char*, static_cast<size_t>(ComputeStay::Count)>
    kComputeStayNames {"moved",    "images",   "GDS",         "memory", "fills",
                       "indirect", "unproven", "other queue"};

// What the GPU thread does when it does not record.
enum class GpuThreadTime : uint8_t {
	NoList,
	Stopped, // All lists.
	Wait,    // Inside a packet, for the card or its callbacks.
	Request, // For other threads.
	Count
};

// KYTY_PERF_LOG=0: no statistics, and nothing is collected for them. Not constant for the tests.
inline bool g_enabled = [] {
	const char* value = std::getenv("KYTY_PERF_LOG");
	return value == nullptr || value[0] != '0';
}();

// Stands still without statistics. What the emulator acts on, and the faults that check modes report,
// have to be std::atomic instead.
class Counter {
public:
	constexpr Counter(uint64_t value = 0) noexcept: m_value(value) {}
	uint64_t fetch_add(uint64_t value, std::memory_order order = std::memory_order_seq_cst) noexcept {
		return g_enabled ? m_value.fetch_add(value, order) : 0;
	}
	void store(uint64_t value, std::memory_order order = std::memory_order_seq_cst) noexcept {
		if (g_enabled) {
			m_value.store(value, order);
		}
	}
	uint64_t exchange(uint64_t value, std::memory_order order = std::memory_order_seq_cst) noexcept {
		return m_value.exchange(value, order);
	}
	[[nodiscard]] uint64_t load(std::memory_order order = std::memory_order_seq_cst) const noexcept {
		return m_value.load(order);
	}
	operator uint64_t() const noexcept { return load(); }
	uint64_t operator=(uint64_t value) noexcept {
		store(value);
		return value;
	}
	// Raises it to value if that is more.
	void Raise(uint64_t value) noexcept {
		if (!g_enabled) {
			return;
		}
		auto known = load(std::memory_order_relaxed);
		while (known < value && !m_value.compare_exchange_weak(known, value, std::memory_order_relaxed)) {
		}
	}

private:
	std::atomic<uint64_t> m_value;
};

// Why the GPU thread prepared a noted draw or dispatch itself (DrawRuns).
enum class RunMiss : uint8_t {
	OwnShort,    // No other thread had begun it, in a run too short to wake one for.
	Own,         // The same in a longer run.
	NoProgram,   // The shader is not known yet, or calls code that the GPU selects.
	NoTables,    // Neither the read-ahead nor the thread itself could read its tables.
	NoModule,    // None is known for what the tables hold.
	FailedCheck,
	Mapping,     // Prepared, but a mapping changed since.
	Shaders,     // Or a shader was put in the place of another one.
	Page,        // Prepared, but a page of its tables was stored to since, maybe beside them.
	Words,       // Prepared, but words changed or the GPU wrote them.
	Count,
};
inline constexpr std::array<const char*, static_cast<size_t>(RunMiss::Count)> kRunMissNames {
    "not begun in a short run", "not begun", "no program", "no tables", "no module", "failed check",
    "mapping changed", "shader replaced", "page stored to", "words changed"};

struct Uploads {
	Counter uploads {0}, bytes {0}, sections {0};
};

struct Stats {
	std::array<Counter, static_cast<size_t>(AsyncWait::Count)> async_waits {};
	// By RunMiss, of draws and of dispatches.
	std::array<std::array<Counter, static_cast<size_t>(RunMiss::Count)>, 2> run_misses {};
	// Of SynchronizeBda: the time until all pages are closed, what it uploads, and the buffers done in one
	// go with the one before them.
	Counter bda_close_ns {0}, bda_upload_bytes {0}, bda_upload_copies {0}, bda_buffers_joined {0};
	// Of bda_close_ns: in protection calls, and waiting for the locks of PageManager and of MemoryTracker. The
	// rest is lookups.
	Counter bda_protects {0}, bda_protect_ns {0}, bda_lock_ns {0}, bda_tracker_lock_ns {0};
	Counter                           async_submits {0};
	std::array<Counter, static_cast<size_t>(ComputeStay::Count)> compute_lists {};
	Counter                           async_dispatches {0};
	Counter                           async_signals {0}; // Held back until the work is done.
	Counter                           async_signal_ns {0};
	Counter                           async_barrier_waits {0}; // For an own held label, without a stop.
	Counter                           async_idle_releases {0}; // Labels stored as nothing else could run.
	std::array<Counter, kPathCount>   readback_paths {};
	std::array<Counter, kReasonCount> wait_count {};
	std::array<Counter, kReasonCount> wait_ns {};
	std::array<Counter, kReasonCount> dl_count {};
	std::array<Counter, kReasonCount> dl_bytes {};
	Counter                           ordered_append_dispatches {0};
	// Ray tracing dispatches whose readback arrived: all instances traced, some left to the walk,
	// all walked; the instances left and why instances had no structure.
	Counter rays_traced {0}, rays_partly {0}, rays_walked {0}, rays_left {0};
	Counter rays_new {0}, rays_changed {0}, rays_other {0};
	Counter               rays_held {0}; // KYTY_RT_EARLY=2.
	std::atomic<uint64_t> rays_held_wrong {0};
	Counter                           ordered_append_groups {0};
	// Write faults on pages with GPU-written bytes, by what became of them.
	Counter                           host_store_faults {0};
	Counter                           host_stores {0};       // Stored in place.
	// gpuBackend.storeRuns: stores made with the one before them, and those that the check mode compared.
	Counter               store_run_stores {0};
	std::atomic<uint64_t> store_run_checked {0}, store_run_wrong {0}; // Since the start.
	// All write faults and those of the thread that ends the game's frames: count and time in our handler.
	Counter fault_count {0}, fault_ns {0}, game_fault_count {0}, game_fault_ns {0};
	Counter game_opened {0}; // Of fast_writes_opened, by that thread.
	// gpuBackend.storeSites: stores that stubs made and left the page closed, pages they opened first, faults of other
	// stores right behind on a page left closed, and pages closed again before the store. Then the first two and the
	// last two on the game's frame thread.
	Counter store_site_closed {0}, store_site_opened {0}, store_site_moved {0}, store_site_vain {0};
	Counter store_site_game {0}, store_site_game_lost {0};
	Counter                           stores_past {0};       // See RepeatedFaults.
	Counter                           loops_opened {0};      // See PrepareLoopStore.
	Counter                           loops_in_place {0};
	Counter                           waits_released {0};    // See FindReadyList.
	// Never reset: the GPU thread's time without recording.
	std::array<Counter, static_cast<size_t>(GpuThreadTime::Count)> gpu_thread_ns {};
	// Never reset, and counted in any case: SubmitTrial compares them.
	std::atomic<uint64_t>                           bda_sync_ns {0}, write_faults {0};
	// Sleeps of the GPU thread while every list waits for a label.
	Counter                           label_sleeps {0}, label_sleep_ns {0};
	Counter                           labels_seen {0}; // By watching instead.
	// Stores over the limit: read back without a wait, waited for the GPU, still made in place.
	Counter                           host_store_finished {0};
	Counter                           host_store_waits {0};
	Counter                           host_store_kept {0};
	Counter                           host_store_copies {0}; // Into cached buffers.
	Counter                           host_store_reads {0};  // Later reads that wait.
	Counter                           cpu_only_loads {0};    // See CpuOnlyLoads.
	// By place, never reset: loads compared before and after the wait, and those that differed.
	std::array<Counter, 3>               cpu_only_checks {};
	std::array<std::atomic<uint64_t>, 3> cpu_only_wrong {};
	// Clean-byte read faults on pages with GPU-written bytes.
	Counter                           host_load_faults {0};
	Counter                           host_loads {0};
	Counter                           host_load_bulk {0};
	Counter                           host_load_checks {0};
	std::atomic<uint64_t>                           host_load_wrong {0};
	// Host-mediated direct writes through the backing alias (KYTY_FAST_WRITES).
	Counter                           fast_writes_libc_calls {0};
	Counter                           fast_writes_libc_bytes {0};
	Counter                           fast_writes_agc_calls {0};
	Counter                           fast_writes_agc_bytes {0};
	Counter                           fast_writes_ro {0};
	Counter                           fast_writes_gpu {0};
	Counter                           fast_writes_opened {0};
	Counter                           fast_writes_invalidated {0};
	Counter                           fast_writes_fallback {0};
	Counter                           fast_writes_checked {0};
	std::atomic<uint64_t>                           fast_writes_wrong {0};
	// Bone matrices written at once, see SkinMatrixWrites. Those to open pages are left to the game.
	Counter                           skin_writes {0};
	Counter                           skin_bytes {0};
	Counter                           skin_open {0};
	Counter                           skin_fallback {0}; // The rest by plain stores.
	Counter                           skin_refused {0};  // Overlap or too many.
	Counter                           skin_checked {0};
	std::atomic<uint64_t>                           skin_wrong {0};
	Counter                           texture_upload_bytes {0};
	Counter                           gc_calls {0};
	Counter                           idle_submits {0};
	Counter                           pass_submits {0}; // Of these: inside a pass.
	Counter                           submits_before_pass {0}; // And before a long one,
	Counter                           submits_between_passes {0}; // at a change of pass,
	Counter                           submits_ahead {0}; // or while the card worked on the last submission.
	Counter                           list_yields {0}; // Graphics lists left for a compute list,
	Counter                           run_yields {0}; // of these right behind a noted run.
	Counter                           run_parts {0}; // Full runs of draws of which only a part was recorded.
	Counter                           evict_ns {0}; // RenderContext::Evict.
	Counter                           evicts_late {0}; // Only at the end of the next frame, as there always was a list.
	Counter                           evicts_at_once {0}; // As the card was full.
	Counter                           long_waits {0}; // Of list_yields: for a list that stays on the graphics queue.
	Counter                           processor_yields {0}; // For one that makes what the guest's processor reads.
	Counter                           processor_submits {0}; // Ahead of the label that tells of such a buffer.
	// By guest queue: lists that were seen to be ready, and until they began.
	std::array<Counter, 57>           list_waits {}, list_wait_ns {};
	Counter                           runs_past_mapping {0}; // Prepared, and kept past a change of the memory map.
	Counter                           readbacks_inside {0}; // Served within a packet.
	Counter                           readbacks_joined {0}; // Shared a copy.
	Counter                           readbacks_recorded {0}; // Of unsubmitted writes.
	Counter                           readbacks_beside {0}; // Of other bytes' pages.
	Counter                           readbacks_page_later {0}; // Waited for a later write to the page than to the bytes.
	Counter                           hot_submits {0};
	// Of them within a list of the compute queue, and those left out there, see KYTY_WHOLE_LISTS.
	Counter                           list_submits {0}, list_submits_left {0};
	Counter                           gpu_srt_words {0}; // Copied on the GPU.
	Counter                           srt_load_calls {0}; // Of ServeSrtWalkerLoad.
	Counter                           srt_load_exceptions {0};
	Counter                           gpu_draw_counts {0};
	Counter                           gpu_instance_counts {0};
	Counter                           hot_copies {0}; // Copied before a read.
	Counter                           hot_pages {0};
	Counter                           hot_cooled {0};   // No longer hot, see HotPages::Forget.
	Counter                           hot_returned {0}; // Of those, read again soon after.
	// Transfer-queue copies whose writes were finished at submission, and the others.
	Counter                           finished_copies {0};
	Counter                           unfinished_copies {0};
	Counter                           requests {0}; // Of SendReadbackSync.
	Counter                           requests_awake {0}; // Answered before the thread slept.
	Counter                           held_up_copies {0}; // Not waited for: see IsHeldUp.
	Counter                           transfer_thread_submits {0};
	Counter                           transfer_thread_ns {0};
	std::atomic<uint64_t>                           transfer_wrong {0}; // Since the start.
	// What threads waited for a copy of finished writes.
	Counter                           finished_waits {0};
	Counter                           finished_wait_ns {0};
	Counter                           finished_wait_peak {0}; // Since the last print.
	std::array<Counter, kComputeBarrierNames.size()> compute_barriers {};
	Counter                           compute_dispatches {0};
	Counter                           compute_overlaps {0};
	Counter                           compute_unordered {0}; // By the guest.
	Counter                           compute_guest_overlaps {0}; // Only thanks to it.
	Counter                           soft_overlaps {0}; // Only thanks to KYTY_DISPATCH_ORDER=1.
	std::array<Counter, kSoftOrderNames.size()> soft_barriers {}; // That it left, by why.
	// Of a dispatch that reads memory by address with one that writes images, whose texels are not there.
	Counter                           compute_address_overlaps {0};
	// Recorded while dispatches waited for a barrier; the next dispatch waits for them all the same.
	Counter                           compute_image_barriers {0};
	Counter                           compute_image_barriers_early {0}; // See NoteImageBarrier.
	Counter                           image_barriers {0}, image_barriers_early {0};
	// Uploads ahead of the command buffer (KYTY_FRONT_COPIES), and in place, by reason.
	Counter uploads_first {0}, uploads_over_writes {0};
	Counter front_sections {0}; // Begun within a submission, for uploads or word copies.
	Counter front_unsignalled {0}; // Of them for uploads with no signal in the section before.
	std::array<Uploads, static_cast<size_t>(UploadFor::Count)> uploads_for {};
	Counter words_first {0}; // Calls that copied shader words ahead.
	std::atomic<uint64_t> front_wrong {0}; // Since the start.
	// Copies of uploaded bytes (KYTY_UPLOAD_JOBS): jobs made by other threads, pieces and jobs made by the
	// GPU thread itself, and waits for a job that another thread was making.
	Counter upload_jobs {0}, upload_job_bytes {0}, upload_inline {0}, upload_inline_bytes {0};
	// Buffers made anew because a request reached beyond them, their bytes, and the bytes of the old ones.
	Counter buffer_joins {0}, buffer_join_bytes {0}, buffer_joined_bytes {0};
	// Of them those that replace one of 8 MB or more: with room on top, without for a neighbour or the end of the
	// addresses, the room, and small neighbours taken in with it.
	Counter buffer_large_joined_bytes {0}; // Of all that those replace.
	Counter buffer_large_joins {0}, buffer_reserves {0}, buffer_blocked {0}, buffer_limited {0};
	Counter buffer_room_bytes {0}, buffer_neighbours {0};
	Counter buffer_growth_reserves {0}, buffer_growth_capped {0}, buffer_clean_merges {0};
	Counter buffer_join_largest {0}, buffer_join_address {0}; // The largest since the last page.
	Counter upload_gpu_waits {0}, upload_gpu_wait_ns {0};
	Counter upload_recorder_waits {0}, upload_recorder_wait_ns {0};
	std::atomic<uint64_t> upload_wrong {0}; // Since the start, with KYTY_UPLOAD_JOBS=2.
	// gpuBackend.uploadQueue: packages on the transfer queue, and those without room. Submissions that wait for
	// one, by whether it was done already.
	Counter               upload_queue_packages {0}, upload_queue_bytes {0}, upload_queue_full {0};
	Counter               upload_queue_passed {0}, upload_queue_waited {0};
	std::atomic<uint64_t> upload_queue_checked {0}, upload_queue_wrong {0}; // Since the start, with 2.
	// gpuBackend.earlyResults: dispatches that ran early, and those that could not by EarlyResults::Refusal. Loads
	// that took their bytes, and the time these waited. With 2 the time from there to the usual bytes.
	Counter                early_made {0}, early_loads {0}, early_wait_ns {0};
	std::array<Counter, 6> early_refused {};
	Counter                early_checked_loads {0}, early_later_ns {0};
	// Since the start: ranges compared, those that differ and those that nothing was written to; all words, and those
	// of them that the early dispatch left alone.
	std::atomic<uint64_t>  early_compared {0}, early_wrong {0}, early_missed {0}, early_words {0}, early_untouched {0};
	std::atomic<uint64_t>  early_wrong_loads {0};
	Counter                           compute_joint_barriers {0}; // CommandBuffer::SyncAll.
	Counter                           compute_write_barriers {0}; // Before a writer.
	Counter                           compute_bda_reused {0}; // Of the same window.
	Counter                           compute_bda_kept {0}; // After another command.
	Counter                           compute_bda_late {0}; // See KYTY_KEEP_BDA_WINDOW=2.
	Counter                           dispatches_noted {0}; // See KYTY_DISPATCH_RUNS.
	Counter                           dispatches_prepared {0};
	Counter                           run_flushes {0}; // That did not end a run of noted draws or dispatches.
	Counter                           run_stores {0};  // The same of labels and short stores.
	Counter                           run_stores_awaited {0}; // That did, as another guest queue waits.
	// WAIT_REG_MEMs that held already and were noted, register lists read behind one or behind a flush, times that
	// one of these did not hold at its turn, and the draws or dispatches that were dropped for it.
	Counter                           run_waits_noted {0}, run_lists_behind {0}, run_goes_back {0}, run_dropped {0};
	Counter                           run_early_lists {0}; // Register lists read ahead of what is noted, see EarlyList.
	Counter                           run_drops {0};       // Of those the ones that did not hold.
	Counter                           old_vertex_tables {0}; // Draws prepared before a noted store to those.
	std::atomic<uint64_t>                           dispatches_wrong {0};
	// Dispatches of programs that once waited for GPU-written words (KYTY_NOTE_READBACKS): noted, prepared by
	// the GPU thread itself after all, and those of them that waited for unfinished GPU work.
	Counter readbacks_noted {0}, readbacks_unprepared {0}, readbacks_waited {0};
	Counter                           missed_module {0}; // The shader of the last RunMiss::NoModule.
	// Stages whose images or buffers LookUpAhead found: used as they were, or checked one by one since
	// something had changed or was not known.
	Counter                           ahead_images {0};
	Counter                           ahead_images_checked {0};
	Counter                           ahead_buffers {0};
	// Buffers of stages prepared ahead that are only read: taken from the draw thread, or found here after all. Then
	// draws whose vertex buffers were taken, and with the check mode those that differ, by a store since or wrong.
	Counter                           finished_buffers {0}, unfinished_buffers {0}, finished_vertices {0};
	Counter                           finished_stored {0}, finished_wrong {0};
	Counter                           ahead_buffers_checked {0};
	std::atomic<uint64_t>                           ahead_wrong {0}; // See KYTY_LOOK_AHEAD=2.
	// JoinWrites: ranges noted for several writes at once, those writes, and errors of its check mode.
	Counter                           write_joins {0}, writes_joined {0};
	std::atomic<uint64_t>                           joins_wrong {0};
	Counter                           textures_kept {0}; // Found in ResolveCache's table.
	Counter                           textures_resolved {0};
	Counter                           textures_refused {0};
	Counter                           image_fills_consumed {0}; // Without a dispatch.
	std::atomic<uint64_t>                           image_fills_cleared {0}; // See KYTY_IMAGE_FILLS.
	std::atomic<uint64_t>                           image_fills_dcc {0};     // Since the start.
	Counter                           image_fill_bytes {0};
	Counter                           image_fills_loaded {0};
	Counter                           image_fills_other {0};
	Counter                           image_fills_checked {0};
	std::atomic<uint64_t>                           image_fills_wrong {0};
	Counter                           fetched_ahead {0}; // Draws and dispatches, see FetchAhead.
	Counter                           run_waits {0}; // For a thread that prepares one.
	Counter                           run_wait_ns {0};
	Counter                           run_wait_peak {0};
	Counter                           draws_noted {0}; // See KYTY_WORKER_READS.
	Counter                           draws_prepared {0};
	Counter                           pipelines_kept {0}; // The last draw's, as nothing it follows from changed.
	Counter                           indirect_noted {0}; // Of the noted ones.
	Counter                           indirect_at_once {0};
	Counter                           lookups_used {0}; // See BufferCache::m_lookups_used.
	Counter                           lookups_done {0};
	Counter                           lookups_taken {0};
	std::atomic<uint64_t>                           draws_wrong {0};
	// Draws whose own buffers replaced some of those bound already, and those whose targets did, which goes
	// unmended, see ExecutePreparedDraw.
	Counter                           draws_rebound {0};
	Counter                           draws_outdated {0};
	Counter                           plain_reads {0}; // KYTY_PLAIN_TABLE_READS=2.
	std::atomic<uint64_t>                           plain_reads_wrong {0};
	Counter                           gpu_closes {0}; // See RecordGpuClose.
	Counter                           gpu_close_runs {0};
	Counter                           upload_frame_peak {0};
	Counter                           lds_peak {0};
	Counter                           scratch_peak {0};
};

// What wrote GPU-modified buffer bytes.
enum class Writer : uint8_t { Unknown, Shader, Fill, Copy, Image, BufferMerge };

struct GpuWrite {
	uint64_t vaddr = 0;
	uint64_t size  = 0;
	uint64_t hash  = 0;
	Writer   writer = Writer::Unknown;
};

// The latest noted writes, and what the GPU thread read back. Empty without statistics, except for the
// predicate a queue is suspended for. GPU thread only.
struct WriteHistory {
	struct Reads {
		uint32_t count     = 0;
		uint32_t unchanged = 0; // Guest memory already held the first dword read back.
		uint32_t repeated  = 0; // One of this reader's last four reads found the same dword.
		uint64_t vaddr     = 0;
		uint64_t size      = 0; // Of the write.
	};
	std::array<GpuWrite, 8192>                                       writes {};
	// Dispatches of a shader that reads memory by address, and the barriers after them by cause.
	struct AddressReader {
		uint32_t                                          count      = 0;
		uint32_t                                          overlapped = 0; // An earlier dispatch.
		std::array<uint32_t, kComputeBarrierNames.size()> barriers {};
	};
	std::map<uint64_t, AddressReader>                                address_readers;
	// Direct dispatches of a shader that once waited for GPU-written words.
	struct ReadbackRun {
		uint32_t noted    = 0;
		uint32_t prepared = 0; // Of the noted ones, by other threads.
		uint32_t held     = 0; // Not noted, as a read came too late not long ago.
		uint32_t others   = 0; // Not noted for any other reason.
		uint32_t late     = 0; // Reads of words that were not copied back yet.
	};
	std::map<uint64_t, ReadbackRun>                                  readback_runs;
	size_t                                                           next = 0;
	// By reason, writer and its shader, reading shader and its use of the value.
	std::map<std::tuple<WaitReason, Writer, uint64_t, uint64_t, uint32_t>, Reads> reads;
	std::map<uint32_t, std::pair<uint32_t, uint64_t>> cp_reads; // PM4 opcode: count, last address.
	// COND_EXEC packets whose predicate the GPU wrote.
	struct {
		uint32_t              count     = 0;
		uint32_t              no_effect = 0; // Not read: the block does nothing either way.
		uint32_t              skipped   = 0; // Read, and zero.
		std::set<std::string> blocks;        // Distinct packet lists already printed.
		uint64_t              suspended = 0; // The predicate a queue is suspended for.
		std::chrono::steady_clock::time_point start;
		std::chrono::steady_clock::duration   waited {}; // Queues suspended; others can run.
	} cond_exec;
	// Queues suspended until the host can read GPU-written words: graphics, then async compute.
	struct Suspended {
		uint32_t                            count   = 0;
		uint32_t                            starved = 0; // No other queue had work for a while.
		std::chrono::steady_clock::duration waited {}, idle {}; // Idle: with nothing else to do.
		uint32_t                            waiting  = 0; // Right now.
		bool                                starving = false;
	};
	std::array<Suspended, 2> suspended;
	// What suspended dispatches waited for: queue as above, reading shader, writer and its shader.
	struct SuspendedRead {
		uint32_t                            count      = 0;
		uint32_t                            unfinished = 0; // The GPU had not finished the write.
		std::chrono::steady_clock::duration waited {};
		uint64_t                            vaddr = 0, size = 0; // Of the latest.
		uint32_t                            uses = 0; // SrtLoadUse bits of the walker's loads.
	};
	std::map<std::tuple<bool, uint64_t, Writer, uint64_t>, SuspendedRead> suspended_reads;
	// Uploads for shaders that read by address, by the strongest thing the command stream passed
	// since the last one. After the first three the guest's stores are ordered before GPU work.
	enum BdaCause : uint8_t { Submission, Wait, Semaphore, Packet, Nothing, BdaCauseCount };
	struct BdaSyncs {
		uint32_t                            count  = 0;
		uint32_t                            filled = 0; // With pages to look at.
		std::chrono::steady_clock::duration time {};
	};
	BdaCause                            bda_cause  = Nothing;
	uint32_t                            bda_packet = 0; // The last one that ended a draw window.
	std::array<BdaSyncs, BdaCauseCount> bda_syncs {};
	std::map<uint32_t, BdaSyncs>        bda_packets; // Those of cause Packet, by opcode.
	// Runs of draws and of dispatches (DrawRuns) by the opcode of the packet that nothing noted can wait behind.
	struct RunEnds {
		uint32_t runs       = 0;
		uint32_t short_runs = 0; // Too short to wake a thread for.
		uint32_t in_short   = 0; // Draws or dispatches in those.
		uint32_t alone      = 0; // Runs of a single one.
	};
	std::array<std::map<uint32_t, RunEnds>, 2> run_ends;
	// Of them those that a WAIT_REG_MEM ended, by draws and dispatches: whether it held when it was reached, by
	// what was noted and by memory. And what a run past those that held would have gone on with.
	enum class WaitState : uint8_t { ByStore, ByMemory, Open, ComputeBehind, Unknown, Count };
	struct WaitEnds {
		std::array<uint32_t, static_cast<size_t>(WaitState::Count)> states {};
		uint32_t wrong = 0; // Seemed to hold, and did not or was held back once the run was recorded.
		uint32_t same_kind = 0, other_kind = 0; // Runs behind it.
		std::array<uint32_t, 2> items {}, in_short {}; // Draws and dispatches of those, and in short ones.
	};
	std::array<WaitEnds, 2> wait_ends;
};

struct Reader {
	uint64_t shader = 0;
	uint32_t uses   = 0; // SrtLoadUse bits.
};
inline thread_local Reader   g_reader;
inline thread_local uint32_t g_cp_opcode = 0; // PM4 opcode being executed.

inline WriteHistory& GetWriteHistory() {
	static WriteHistory history;
	return history;
}

inline void NoteBdaCause(WriteHistory::BdaCause cause, uint32_t opcode = 0) {
	if (!g_enabled) {
		return;
	}
	auto& history     = GetWriteHistory();
	history.bda_cause = std::min(history.bda_cause, cause);
	if (cause == WriteHistory::Packet) {
		history.bda_packet = opcode;
	}
}

inline Stats& GetStats() noexcept;
// GPU thread: image barriers were recorded in place. could_go_first: nothing in the section had used the images,
// so they could go before it. Only counted.
inline void NoteImageBarrier(bool parts_dispatches, bool could_go_first);
// GPU thread: a packet ends a run of so many.
inline void RecordRunEnd(bool dispatches, uint32_t opcode, uint32_t length, bool is_short) {
	if (!g_enabled) [[likely]] {
		return;
	}
	auto& ends = GetWriteHistory().run_ends[dispatches ? 1u : 0u][opcode];
	ends.runs++;
	ends.short_runs += is_short ? 1u : 0u;
	ends.in_short += is_short ? length : 0u;
	ends.alone += length == 1u ? 1u : 0u;
}

inline void RecordListWait(uint32_t queue, std::chrono::nanoseconds waited) noexcept {
	auto& stats = GetStats();
	stats.list_waits[queue].fetch_add(1, std::memory_order_relaxed);
	stats.list_wait_ns[queue].fetch_add(static_cast<uint64_t>(waited.count()), std::memory_order_relaxed);
}

inline thread_local RunMiss t_run_miss = RunMiss::Own; // The last one of this thread.
inline void RecordRunMiss(bool dispatch, RunMiss why) noexcept {
	t_run_miss = why;
	GetStats().run_misses[dispatch ? 1 : 0][static_cast<size_t>(why)].fetch_add(1, std::memory_order_relaxed);
}
inline void RecordBdaSync(bool filled, std::chrono::steady_clock::duration time) {
	GetStats().bda_sync_ns.fetch_add(
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(time).count()),
	    std::memory_order_relaxed);
	if (!g_enabled) {
		return;
	}
	auto&      history = GetWriteHistory();
	const auto cause   = std::exchange(history.bda_cause, WriteHistory::Nothing);
	const auto add     = [&](WriteHistory::BdaSyncs& syncs) {
		syncs.count++;
		syncs.filled += filled ? 1 : 0;
		syncs.time += time;
	};
	add(history.bda_syncs[cause]);
	if (cause == WriteHistory::Packet) {
		add(history.bda_packets[history.bda_packet]);
	}
}

inline void RecordCpRead(uint64_t vaddr) {
	if (!g_enabled) {
		return;
	}
	auto& [count, last] = GetWriteHistory().cp_reads[g_cp_opcode];
	count++;
	last = vaddr;
}

inline thread_local Writer   g_writer      = Writer::Unknown;
inline thread_local uint64_t g_writer_hash = 0;

struct ScopedWriter {
	Writer   writer = g_writer;
	uint64_t hash   = g_writer_hash;
	explicit ScopedWriter(Writer w, uint64_t h = 0) noexcept {
		g_writer      = w;
		g_writer_hash = h;
	}
	~ScopedWriter() noexcept {
		g_writer      = writer;
		g_writer_hash = hash;
	}
};

// gpuBackend.readSites, see ReadSites. Set before the game runs.
inline bool g_read_sites_on = false;
// What the read fault that this thread handles waited for, or null.
struct FaultWait {
	uint64_t ns     = 0;
	uint64_t writer = 0; // Shader, or 0 if unknown.
};
inline thread_local FaultWait* t_fault_wait = nullptr;

[[nodiscard]] inline bool RemembersGpuWrites() noexcept { return g_enabled || g_read_sites_on; }

inline void RecordGpuWrite(uint64_t vaddr, uint64_t size) noexcept {
	if (!RemembersGpuWrites()) {
		return;
	}
	auto& history = GetWriteHistory();
	history.writes[history.next++ % history.writes.size()] = {vaddr, size, g_writer_hash, g_writer};
}

inline Stats& GetStats() noexcept {
	static Stats s;
	return s;
}

inline void NoteImageBarrier(bool parts_dispatches, bool could_go_first) {
	auto&          stats = GetStats();
	const uint64_t early = could_go_first ? 1 : 0;
	stats.image_barriers.fetch_add(1, std::memory_order_relaxed);
	stats.image_barriers_early.fetch_add(early, std::memory_order_relaxed);
	if (parts_dispatches) {
		stats.compute_image_barriers.fetch_add(1, std::memory_order_relaxed);
		stats.compute_image_barriers_early.fetch_add(early, std::memory_order_relaxed);
	}
}

inline thread_local WaitReason g_current_reason = WaitReason::Unknown;

inline WaitReason CurrentWaitReason() noexcept {
	return g_current_reason;
}

struct ScopedWaitReason {
	WaitReason prev;
	explicit ScopedWaitReason(WaitReason r) noexcept: prev(g_current_reason) {
		g_current_reason = r;
	}
	~ScopedWaitReason() noexcept { g_current_reason = prev; }
};

struct ScopedWaitReasonIfUnknown {
	WaitReason prev;
	explicit ScopedWaitReasonIfUnknown(WaitReason r) noexcept: prev(g_current_reason) {
		if (g_current_reason == WaitReason::Unknown) {
			g_current_reason = r;
		}
	}
	~ScopedWaitReasonIfUnknown() noexcept { g_current_reason = prev; }
};

// Set on the GPU thread with statistics on, except where the time already counts for something else.
inline thread_local bool t_counts_gpu_thread = false;
inline constexpr size_t  MaxGpuThreadSpans   = 4096;
inline thread_local std::vector<GpuThreadSpan> t_gpu_thread_spans;
inline thread_local bool                       t_open_span_active   = false;
inline thread_local uint8_t                    t_open_span_kind     = 0;
inline thread_local double                     t_open_span_begin_ms = 0.0;

inline void PushGpuThreadSpan(GpuThreadTime what, double begin_ms, double end_ms) noexcept {
	if (end_ms > begin_ms && t_gpu_thread_spans.size() < MaxGpuThreadSpans) {
		t_gpu_thread_spans.push_back({static_cast<uint8_t>(what), begin_ms, end_ms});
	}
}

// Drains all GPU-thread idle/wait spans ended since the last call, plus the prefix of any scope
// still open (such as a guest Request calling Submit), advancing that open scope's start to now_ms.
inline void TakeGpuThreadSpans(std::vector<GpuThreadSpan>& out, double now_ms) {
	out.clear();
	if (!t_gpu_thread_spans.empty()) {
		out.swap(t_gpu_thread_spans);
	}
	if (t_open_span_active && now_ms > t_open_span_begin_ms) {
		out.push_back({t_open_span_kind, t_open_span_begin_ms, now_ms});
		t_open_span_begin_ms = now_ms;
	}
}

inline void AddGpuThreadTime(GpuThreadTime what, uint64_t ns) noexcept {
	if (t_counts_gpu_thread) {
		GetStats().gpu_thread_ns[static_cast<size_t>(what)].fetch_add(ns, std::memory_order_relaxed);
	}
}

// Counts its lifetime on the GPU thread, and nothing within it.
class GpuThreadScope {
public:
	explicit GpuThreadScope(GpuThreadTime what) noexcept
	    : m_what(what), m_counts(std::exchange(t_counts_gpu_thread, false)),
	      m_start(m_counts ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {}) {
		if (m_counts) {
			t_open_span_active   = true;
			t_open_span_kind     = static_cast<uint8_t>(what);
			t_open_span_begin_ms = FrameChain::Now();
		}
	}
	~GpuThreadScope() noexcept {
		t_counts_gpu_thread = m_counts;
		if (m_counts) {
			const auto now    = std::chrono::steady_clock::now();
			const auto now_ms = FrameChain::Now();
			AddGpuThreadTime(m_what, static_cast<uint64_t>(
			                             std::chrono::duration_cast<std::chrono::nanoseconds>(
			                                 now - m_start)
			                                 .count()));
			PushGpuThreadSpan(m_what, t_open_span_begin_ms, now_ms);
			t_open_span_active = false;
		}
	}
	GpuThreadScope(const GpuThreadScope&)            = delete;
	GpuThreadScope& operator=(const GpuThreadScope&) = delete;

private:
	GpuThreadTime                         m_what;
	bool                                  m_counts;
	std::chrono::steady_clock::time_point m_start;
};

inline void RecordWait(WaitReason r, uint64_t ns) noexcept {
	if (t_counts_gpu_thread && ns != 0) {
		const double end_ms = FrameChain::Now();
		PushGpuThreadSpan(GpuThreadTime::Wait, end_ms - static_cast<double>(ns) / 1e6, end_ms);
	}
	AddGpuThreadTime(GpuThreadTime::Wait, ns);
	const auto idx = static_cast<size_t>(r);
	if (idx < kReasonCount) {
		auto& s = GetStats();
		s.wait_count[idx].fetch_add(1, std::memory_order_relaxed);
		s.wait_ns[idx].fetch_add(ns, std::memory_order_relaxed);
	}
}

// What a wait for the card counts as in the line of a long frame.
inline Common::LongFrames::Part CardPart() noexcept {
	using enum Common::LongFrames::Part;
	switch (g_current_reason) {
		case WaitReason::Unknown:
		case WaitReason::PriorityThread:
		case WaitReason::Finish:
		case WaitReason::FaultManager:
		case WaitReason::OcclusionQuery:
		case WaitReason::RayTracingArea:
		case WaitReason::CommandPool:
		case WaitReason::ImageHeapFull:
		case WaitReason::Present:
		case WaitReason::Upscaler:
		case WaitReason::Count: return Card;
		case WaitReason::BufferGc: return Eviction;
		case WaitReason::StreamWrap: return Ring;
		default: return Readback;
	}
}

inline void RecordDownload(WaitReason r, uint64_t bytes) noexcept {
	const auto idx = static_cast<size_t>(r);
	if (idx < kReasonCount) {
		auto& s = GetStats();
		s.dl_count[idx].fetch_add(1, std::memory_order_relaxed);
		s.dl_bytes[idx].fetch_add(bytes, std::memory_order_relaxed);
	}
}

inline void RecordReadback(ReadbackPath path) noexcept {
	GetStats().readback_paths[static_cast<size_t>(path)].fetch_add(1, std::memory_order_relaxed);
}

// Readbacks by reason and 64 KiB guest block since the last print. GPU thread only.
inline std::map<std::pair<uint64_t, WaitReason>, uint32_t>& ReadbackSites() {
	static std::map<std::pair<uint64_t, WaitReason>, uint32_t> sites;
	return sites;
}

// One access of a guest thread that waits for data of the card, by what it had to wait for in the end.
class ReadWait {
public:
	enum Kind : uint8_t {
		Request,   // Only the GPU thread's answer.
		Copy,      // Finished data.
		Image,     // Whose copy was recorded with it.
		Submitted, // The card had it still to write.
		Recorded,  // It was not even submitted.
		Kinds
	};
	struct Sum {
		uint64_t                    ns = 0, game_ns = 0, asked_ns = 0, game_asked_ns = 0;
		std::array<uint32_t, Kinds> kinds {};
	};
	struct Sites {
		std::mutex                                    mutex;
		std::map<std::pair<uint64_t, uint64_t>, Sum> sums; // By 64 KiB block and shader that wrote it, if known.
	};
	static Sites& GetSites() {
		static Sites sites;
		return sites;
	}

	ReadWait(uint64_t address, bool counts) noexcept
	    : m_address(address), m_fault(counts ? t_fault_wait : nullptr),
	      m_counts(counts && (g_enabled || m_fault != nullptr)) {
		if (m_counts) m_start = std::chrono::steady_clock::now();
	}
	~ReadWait() {
		if (!m_counts) [[likely]] {
			return;
		}
		const auto ns = Since(m_start);
		if (m_fault != nullptr) [[unlikely]] {
			m_fault->ns += ns;
			m_fault->writer = m_writer != 0 ? m_writer : m_fault->writer;
		}
		if (!g_enabled) {
			return;
		}
		const bool game = Common::LongFrames::IsWatched(Common::LongFrames::Who::Game);
		if (game) {
			Common::LongFrames::NoteGameReadback(m_address, m_writer, ns);
		}
		auto&            sites = GetSites();
		std::scoped_lock lock {sites.mutex};
		auto&            sum = sites.sums[{m_address >> 16u, m_writer}];
		sum.ns += ns;
		sum.game_ns += game ? ns : 0;
		if (game && m_writer == FrameChain::Heights) FrameChain::NoteAwake();
		sum.asked_ns += m_asked_ns;
		sum.game_asked_ns += game ? m_asked_ns : 0;
		sum.kinds[m_kind]++;
	}
	ReadWait(const ReadWait&)            = delete;
	ReadWait& operator=(const ReadWait&) = delete;

	void Asks() noexcept {
		if (m_counts) m_asks = std::chrono::steady_clock::now();
	}
	void Answered() noexcept {
		if (m_counts) m_asked_ns += Since(m_asks);
	}
	void Waits(Kind kind, uint64_t writer) noexcept {
		m_kind   = std::max(m_kind, kind);
		m_writer = writer != 0 ? writer : m_writer;
	}

private:
	static uint64_t Since(std::chrono::steady_clock::time_point start) noexcept {
		return static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
	}

	uint64_t                              m_address;
	FaultWait*                            m_fault;
	bool                                  m_counts;
	Kind                                  m_kind     = Request;
	uint64_t                              m_writer   = 0;
	uint64_t                              m_asked_ns = 0;
	std::chrono::steady_clock::time_point m_start, m_asks;
};

inline void PrintReadWaits(std::FILE* out, double frames) {
	std::map<std::pair<uint64_t, uint64_t>, ReadWait::Sum> sums;
	{
		auto&            sites = ReadWait::GetSites();
		std::scoped_lock lock {sites.mutex};
		sums.swap(sites.sums);
	}
	const auto    ms = [&](uint64_t ns) { return static_cast<double>(ns) / 1e6 / frames; };
	ReadWait::Sum all;
	std::vector<std::pair<std::pair<uint64_t, uint64_t>, ReadWait::Sum>> top(sums.begin(), sums.end());
	for (const auto& [site, sum]: top) {
		all.ns += sum.ns;
		all.game_ns += sum.game_ns;
		all.asked_ns += sum.asked_ns;
		all.game_asked_ns += sum.game_asked_ns;
	}
	// Those that hold up the thread that ends the frames come first.
	std::ranges::sort(top, [](const auto& a, const auto& b) {
		return std::pair {a.second.game_ns, a.second.ns} > std::pair {b.second.game_ns, b.second.ns};
	});
	std::fprintf(out,
	             "  READ_WAITS of guest threads for data of the card, ms per frame: %.2f, of them on the game's frame "
	             "thread %.2f, until the GPU thread answered all %.2f, that one %.2f. By 64K block and writer, ms of "
	             "that thread / of all, times: only asked, copied, image, submitted, not submitted:\n",
	             ms(all.ns), ms(all.game_ns), ms(all.asked_ns), ms(all.game_asked_ns));
	top.resize(std::min<size_t>(top.size(), 10));
	for (const auto& [site, sum]: top) {
		std::fprintf(out, "    0x%llx0000 by %016llx: %.2f / %.2f, asked %.2f | %.2f %.2f %.2f %.2f %.2f\n",
		             static_cast<unsigned long long>(site.first), static_cast<unsigned long long>(site.second),
		             ms(sum.game_ns), ms(sum.ns), ms(sum.asked_ns), sum.kinds[0] / frames, sum.kinds[1] / frames,
		             sum.kinds[2] / frames, sum.kinds[3] / frames, sum.kinds[4] / frames);
	}
}

// Ranges stored in place by 64 KiB guest block since the last print: next to GPU-written bytes, and
// over some. GPU-written means bound to a shader for writing. GPU thread only.
inline std::map<uint64_t, std::pair<uint32_t, uint32_t>>& HostStoreSites() {
	static std::map<uint64_t, std::pair<uint32_t, uint32_t>> sites;
	return sites;
}

// Around the handling of a write fault. Windows needs about 2 us more to get here and back.
class WriteFaultTimer final {
public:
	WriteFaultTimer() noexcept {
		if (g_enabled) m_start = std::chrono::steady_clock::now();
	}
	~WriteFaultTimer() {
		if (!g_enabled) return;
		const auto ns = static_cast<uint64_t>(
		    std::chrono::nanoseconds(std::chrono::steady_clock::now() - m_start).count());
		auto& s = GetStats();
		s.fault_count.fetch_add(1, std::memory_order_relaxed);
		s.fault_ns.fetch_add(ns, std::memory_order_relaxed);
		if (Common::LongFrames::IsWatched(Common::LongFrames::Who::Game)) {
			s.game_fault_count.fetch_add(1, std::memory_order_relaxed);
			s.game_fault_ns.fetch_add(ns, std::memory_order_relaxed);
		}
	}
	KYTY_CLASS_NO_COPY(WriteFaultTimer);

private:
	std::chrono::steady_clock::time_point m_start {};
};

inline void RecordHostStore(uint64_t vaddr, bool over_gpu_bytes) {
	if (!g_enabled) {
		return;
	}
	auto& [beside, over] = HostStoreSites()[vaddr >> 16u];
	++(over_gpu_bytes ? over : beside);
}

inline void RecordReadbackSite(uint64_t vaddr) {
	if (!g_enabled) {
		return;
	}
	++ReadbackSites()[{vaddr >> 16u, g_current_reason}];
}

inline GpuWrite LatestGpuWrite(uint64_t vaddr, uint64_t size) {
	const auto& history = GetWriteHistory();
	for (size_t i = 1; i <= std::min(history.next, history.writes.size()); ++i) {
		const auto& write = history.writes[(history.next - i) % history.writes.size()];
		if (write.vaddr < vaddr + size && vaddr < write.vaddr + write.size) {
			return write;
		}
	}
	return {};
}

inline void RecordGpuRead(uint64_t vaddr, uint64_t size, bool changed, uint32_t value) {
	if (!g_enabled) {
		return;
	}
	auto&      history = GetWriteHistory();
	const auto found   = LatestGpuWrite(vaddr, size);
	const std::tuple key {g_current_reason, found.writer, found.hash, g_reader.shader, g_reader.uses};
	static std::map<std::tuple<WaitReason, Writer, uint64_t, uint64_t, uint32_t>, std::array<uint64_t, 4>> recent;
	auto& last = recent.try_emplace(key, std::array {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX}).first->second;
	auto& reads = history.reads[key];
	reads.repeated += std::ranges::find(last, uint64_t {value}) != last.end() ? 1 : 0;
	std::ranges::rotate(last, last.begin() + 1);
	last.back() = value;
	reads.count++;
	reads.unchanged += changed ? 0 : 1;
	reads.vaddr = vaddr;
	reads.size  = found.size;
}

// Cached images freed, by the source line that freed them. Texture cache lock held.
struct ImageFrees {
	struct Site {
		uint32_t count      = 0;
		uint32_t heap       = 0; // Still selected by a resident image heap.
		uint32_t recreated  = 0; // The same guest range and format came back within 256 frames.
		uint32_t gpu_mod    = 0;
		uint64_t bytes      = 0;
		uint64_t gap_frames = 0; // Sum over the recreated.
	};
	std::map<uint32_t, Site> sites;
	// By guest address, size and format: the line and frame of the latest free.
	std::map<std::tuple<uint64_t, uint64_t, uint32_t>, std::pair<uint32_t, uint64_t>> freed;
	struct Pair {
		uint32_t           count = 0;
		uint64_t           bytes = 0;
		std::set<uint64_t> addresses; // Of the freed images.
		std::set<uint64_t> shaders;
	};
	// By line, freed image and the lookup that replaced it.
	std::map<std::string, Pair> pairs;
};

// The shader whose images are being bound.
inline thread_local uint64_t g_image_shader = 0;

inline ImageFrees& GetImageFrees() {
	static ImageFrees frees;
	return frees;
}

inline void PrintImageFrees(FILE* out, double seconds, uint64_t frame) {
	auto& frees = GetImageFrees();
	std::fprintf(out, "    image frees by textureCache.cpp line (image loads %.1f MB/s):",
	             GetStats().texture_upload_bytes.exchange(0, std::memory_order_relaxed) /
	                 (1024.0 * 1024.0) / seconds);
	for (const auto& [line, site]: frees.sites) {
		std::fprintf(out, " [%u: %.1f/s %.1f MB/s heap %u gpu_mod %u recreated %u after %.1f frames]",
		             line, site.count / seconds, site.bytes / (1024.0 * 1024.0) / seconds,
		             site.heap, site.gpu_mod, site.recreated,
		             site.recreated != 0 ? static_cast<double>(site.gap_frames) / site.recreated : 0.0);
	}
	std::fprintf(out, "\n");
	std::vector<std::pair<std::string, ImageFrees::Pair>> pairs(frees.pairs.begin(), frees.pairs.end());
	std::ranges::sort(pairs, [](const auto& a, const auto& b) {
		return std::pair {a.second.count, a.second.bytes} > std::pair {b.second.count, b.second.bytes};
	});
	pairs.resize(std::min<size_t>(pairs.size(), 40));
	for (const auto& [name, pair]: pairs) {
		std::fprintf(out, "      freed x%u %.2f MB %s | %zu addresses:", pair.count,
		             pair.bytes / (1024.0 * 1024.0), name.c_str(), pair.addresses.size());
		size_t shown = 0;
		for (const auto address: pair.addresses) {
			if (shown++ == 3) break;
			std::fprintf(out, " 0x%llx", static_cast<unsigned long long>(address));
		}
		std::fprintf(out, " | %zu shaders:", pair.shaders.size());
		shown = 0;
		for (const auto shader: pair.shaders) {
			if (shown++ == 3) break;
			std::fprintf(out, " %016llx", static_cast<unsigned long long>(shader));
		}
		std::fprintf(out, "\n");
	}
	frees.pairs.clear();
	frees.sites.clear();
	std::erase_if(frees.freed, [&](const auto& entry) { return frame - entry.second.second > 256; });
}

// Why an image was filled from guest memory or a buffer.
enum class UploadReason : uint8_t {
	New,      // Created or reused for another use, never filled before.
	CpuWrite, // The guest or the emulator wrote to its pages.
	GpuWrite, // A buffer over its memory was written.
	Count
};

// Since the last print, by guest address, size and format. Texture cache lock held, GPU thread only.
struct ImageUpload {
	std::string                                                    name;
	uint64_t                                                       bytes = 0;
	std::array<uint32_t, static_cast<size_t>(UploadReason::Count)> reasons {};
	uint64_t                                                       shader       = 0; // Last to bind images.
	uint64_t                                                       writer       = 0; // Of the latest GpuWrite.
	uint64_t                                                       writer_vaddr = 0;
	uint64_t                                                       writer_size  = 0;
	Writer                                                         writer_kind  = Writer::Unknown;
	const char*                                                    bind_kind    = "";
};

inline const char* WriterName(Writer writer) noexcept {
	switch (writer) {
		case Writer::Shader: return "Shader";
		case Writer::Fill: return "Fill";
		case Writer::Copy: return "Copy";
		case Writer::Image: return "Image";
		case Writer::BufferMerge: return "Merge";
		default: return "Unknown";
	}
}

inline std::map<std::tuple<uint64_t, uint64_t, uint32_t>, ImageUpload>& GetImageUploads() {
	static std::map<std::tuple<uint64_t, uint64_t, uint32_t>, ImageUpload> uploads;
	return uploads;
}

// Returns the image's name, empty the first time since the last print.
inline std::string& RecordImageUpload(uint64_t vaddr, uint64_t size, uint32_t format,
                                      UploadReason reason, uint64_t bytes,
                                      const char* bind_kind = "") {
	auto& upload     = GetImageUploads()[{vaddr, size, format}];
	upload.bytes += bytes;
	upload.reasons[static_cast<size_t>(reason)]++;
	upload.shader    = g_image_shader;
	upload.bind_kind = bind_kind;
	if (reason == UploadReason::GpuWrite) {
		// Mostly only a write from the image's start on makes it load again, see InvalidateMemoryFromGPU.
		auto w = LatestGpuWrite(vaddr, 1);
		if (w.size == 0) {
			w = LatestGpuWrite(vaddr, size);
		}
		upload.writer       = w.hash;
		upload.writer_vaddr = w.vaddr;
		upload.writer_size  = w.size;
		upload.writer_kind  = w.writer;
	}
	return upload.name;
}

struct ImageDownload {
	std::string name;
	uint64_t    bytes   = 0;
	uint32_t    gc      = 0;
	uint32_t    queued  = 0;
};

inline std::map<std::tuple<uint64_t, uint64_t, uint32_t>, ImageDownload>& GetImageDownloads() {
	static std::map<std::tuple<uint64_t, uint64_t, uint32_t>, ImageDownload> downloads;
	return downloads;
}

inline std::string& RecordImageDownload(uint64_t vaddr, uint64_t size, uint32_t format,
                                        uint64_t bytes, bool from_gc) {
	auto& dl = GetImageDownloads()[{vaddr, size, format}];
	dl.bytes += bytes;
	if (from_gc) {
		dl.gc++;
	} else {
		dl.queued++;
	}
	return dl.name;
}

inline void PrintImageUploads(FILE* out) {
	auto&                                         uploads = GetImageUploads();
	std::vector<std::pair<uint64_t, ImageUpload>> largest;
	for (auto& [key, upload]: uploads) {
		largest.emplace_back(std::get<0>(key), std::move(upload));
	}
	std::ranges::sort(largest, std::greater {}, [](const auto& entry) { return entry.second.bytes; });
	std::fprintf(out, "    image uploads: %zu images, the largest:\n", largest.size());
	largest.resize(std::min<size_t>(largest.size(), 10));
	for (const auto& [vaddr, upload]: largest) {
		std::fprintf(out,
		             "      %.2f MB 0x%llx %s | new x%u, CPU write x%u, GPU write x%u by %016llx "
		             "(%s 0x%llx+0x%llx) | %s last bound by %016llx\n",
		             upload.bytes / (1024.0 * 1024.0), static_cast<unsigned long long>(vaddr),
		             upload.name.c_str(), upload.reasons[0], upload.reasons[1], upload.reasons[2],
		             static_cast<unsigned long long>(upload.writer),
		             WriterName(upload.writer_kind),
		             static_cast<unsigned long long>(upload.writer_vaddr),
		             static_cast<unsigned long long>(upload.writer_size),
		             upload.bind_kind[0] != '\0' ? upload.bind_kind : "images",
		             static_cast<unsigned long long>(upload.shader));
	}
	uploads.clear();

	auto& downloads = GetImageDownloads();
	if (!downloads.empty()) {
		std::vector<std::pair<uint64_t, ImageDownload>> top_dl;
		uint64_t                                        total_dl = 0;
		for (auto& [key, dl]: downloads) {
			total_dl += dl.bytes;
			top_dl.emplace_back(std::get<0>(key), std::move(dl));
		}
		std::ranges::sort(top_dl, std::greater {}, [](const auto& e) { return e.second.bytes; });
		std::fprintf(out, "    image downloads: %zu images (%.2f MB total), the largest:\n",
		             top_dl.size(), total_dl / (1024.0 * 1024.0));
		top_dl.resize(std::min<size_t>(top_dl.size(), 6));
		for (const auto& [vaddr, dl]: top_dl) {
			std::fprintf(out, "      %.2f MB 0x%llx %s | gc x%u, queued x%u\n",
			             dl.bytes / (1024.0 * 1024.0), static_cast<unsigned long long>(vaddr),
			             dl.name.c_str(), dl.gc, dl.queued);
		}
		downloads.clear();
	}
}

inline void RecordPeak(Counter& peak, uint64_t value) noexcept {
	peak.Raise(value);
}

inline void RecordFinishedCopyWait(uint64_t ns) noexcept {
	auto& s = GetStats();
	s.finished_waits.fetch_add(1, std::memory_order_relaxed);
	s.finished_wait_ns.fetch_add(ns, std::memory_order_relaxed);
	RecordPeak(s.finished_wait_peak, ns);
}

inline void RecordOrderedAppend(uint64_t groups) noexcept {
	auto& s = GetStats();
	s.ordered_append_dispatches.fetch_add(1, std::memory_order_relaxed);
	s.ordered_append_groups.fetch_add(groups, std::memory_order_relaxed);
}

inline bool TakePrintInterval(double& out_seconds) noexcept {
	using Clock = std::chrono::steady_clock;
	static Clock::time_point last = Clock::now();
	const auto               now  = Clock::now();
	const double             sec  = std::chrono::duration<double>(now - last).count();
	if (sec < 2.0) {
		return false;
	}
	last        = now;
	out_seconds = sec;
	return true;
}

inline void PrintWaitAndDownloadStats(FILE* out, double seconds) {
	auto& s       = GetStats();
	const auto gc = s.gc_calls.exchange(0, std::memory_order_relaxed);
	const auto oa_d = s.ordered_append_dispatches.exchange(0, std::memory_order_relaxed);
	const auto oa_g = s.ordered_append_groups.exchange(0, std::memory_order_relaxed);
	std::fprintf(out, "\n[PERF_DIAG %.2fs] gc_calls=%llu (%.1f/s) ordered_append=%llu dispatches (%llu groups)\n",
	             seconds, static_cast<unsigned long long>(gc), gc / seconds,
	             static_cast<unsigned long long>(oa_d), static_cast<unsigned long long>(oa_g));
	std::fprintf(out, "  WAITS:\n");
	for (size_t i = 0; i < kReasonCount; ++i) {
		const auto cnt = s.wait_count[i].exchange(0, std::memory_order_relaxed);
		const auto ns  = s.wait_ns[i].exchange(0, std::memory_order_relaxed);
		if (cnt == 0 && ns == 0) {
			continue;
		}
		const double ms_total = static_cast<double>(ns) / 1e6;
		const double ms_per_s = ms_total / seconds;
		const double avg_ms   = cnt > 0 ? ms_total / static_cast<double>(cnt) : 0.0;
		std::fprintf(out, "    %-20s: %6llu waits (%6.1f/s) | %7.1f ms/s (avg %.2f ms)\n",
		             WaitReasonName(static_cast<WaitReason>(i)),
		             static_cast<unsigned long long>(cnt), cnt / seconds, ms_per_s, avg_ms);
	}
	std::fprintf(out, "  BUFFER_DOWNLOADS:\n");
	for (size_t i = 0; i < kReasonCount; ++i) {
		const auto cnt   = s.dl_count[i].exchange(0, std::memory_order_relaxed);
		const auto bytes = s.dl_bytes[i].exchange(0, std::memory_order_relaxed);
		if (cnt == 0 && bytes == 0) {
			continue;
		}
		const double mb_s = static_cast<double>(bytes) / (1024.0 * 1024.0) / seconds;
		std::fprintf(out, "    %-20s: %6llu calls (%6.1f/s) | %7.2f MB/s\n",
		             WaitReasonName(static_cast<WaitReason>(i)),
		             static_cast<unsigned long long>(cnt), cnt / seconds, mb_s);
	}
	const auto path = [&](ReadbackPath p) {
		return s.readback_paths[static_cast<size_t>(p)].exchange(0, std::memory_order_relaxed) /
		       seconds;
	};
	std::fprintf(out,
	             "  READBACK_PATHS: transfer_ready=%.1f/s transfer_pending=%.1f/s deferred=%.1f/s "
	             "guest_transfer=%.1f/s drain=%.1f/s | early submits: idle=%.1f/s (inside a "
	             "pass %.1f/s) hot=%.1f/s | requests %.1f/s, answered before a sleep %.1f/s\n",
	             path(ReadbackPath::TransferReady), path(ReadbackPath::TransferPending),
	             path(ReadbackPath::Deferred), path(ReadbackPath::GuestTransfer),
	             path(ReadbackPath::Drain),
	             s.idle_submits.exchange(0, std::memory_order_relaxed) / seconds,
	             s.pass_submits.exchange(0, std::memory_order_relaxed) / seconds,
	             s.hot_submits.exchange(0, std::memory_order_relaxed) / seconds,
	             s.requests.exchange(0, std::memory_order_relaxed) / seconds,
	             s.requests_awake.exchange(0, std::memory_order_relaxed) / seconds);
	{
		const auto faults = s.host_store_faults.exchange(0, std::memory_order_relaxed);
		const auto stored = s.host_stores.exchange(0, std::memory_order_relaxed);
		const auto done   = s.host_store_finished.exchange(0, std::memory_order_relaxed);
		const auto waits  = s.host_store_waits.exchange(0, std::memory_order_relaxed);
		const auto bulk   = done + waits;
		std::fprintf(out,
		             "  STORES_IN_PLACE: %.1f/s of %.1f/s write faults on GPU data (bulk %.1f/s, other "
		             "%.1f/s) | buffer copies %.1f/s | same page read back later %.1f/s\n",
		             stored / seconds, faults / seconds, bulk / seconds,
		             static_cast<double>(faults - std::min(faults, stored + bulk)) / seconds,
		             s.host_store_copies.exchange(0, std::memory_order_relaxed) / seconds,
		             s.host_store_reads.exchange(0, std::memory_order_relaxed) / seconds);
		std::fprintf(out,
		             "  WRITE_FAULTS: %.1f/s, %.2f ms/s in their handler, of them on the game's frame thread %.1f/s, "
		             "%.2f ms/s, and %.1f/s pages opened by its fast writes | made with the store before %.1f/s, "
		             "checked %llu wrong %llu\n",
		             s.fault_count.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fault_ns.exchange(0, std::memory_order_relaxed) / 1e6 / seconds,
		             s.game_fault_count.exchange(0, std::memory_order_relaxed) / seconds,
		             s.game_fault_ns.exchange(0, std::memory_order_relaxed) / 1e6 / seconds,
		             s.game_opened.exchange(0, std::memory_order_relaxed) / seconds,
		             s.store_run_stores.exchange(0, std::memory_order_relaxed) / seconds,
		             static_cast<unsigned long long>(s.store_run_checked.load(std::memory_order_relaxed)),
		             static_cast<unsigned long long>(s.store_run_wrong.load(std::memory_order_relaxed)));
		const auto take_rate = [&](Counter& counter) { return counter.exchange(0, std::memory_order_relaxed) / seconds; };
		const auto left_closed = take_rate(s.store_site_closed), opened_first = take_rate(s.store_site_opened);
		const auto moved = take_rate(s.store_site_moved), in_vain = take_rate(s.store_site_vain);
		const auto on_game = take_rate(s.store_site_game), game_lost = take_rate(s.store_site_game_lost);
		std::fprintf(out,
		             "  STORE_SITES: faults avoided %.1f/s, on the game's frame thread %.1f/s = stores of stubs that left "
		             "the page closed %.1f + pages opened by stubs %.1f - faults moved to a store behind them %.1f - pages "
		             "closed again before the store %.1f\n",
		             left_closed + opened_first - moved - in_vain, on_game - game_lost, left_closed, opened_first, moved,
		             in_vain);
		std::fprintf(out,
		             "    over the limit: GPU finished %.1f/s, waited for it %.1f/s, kept in place "
		             "%.1f/s | loads of CPU-written bytes without a wait %.1f/s\n",
		             done / seconds, waits / seconds,
		             s.host_store_kept.exchange(0, std::memory_order_relaxed) / seconds,
		             s.cpu_only_loads.exchange(0, std::memory_order_relaxed) / seconds);
		std::fprintf(out,
		             "  FAST_WRITES: libc=%.1f/s (%.1f KB/s) agc=%.1f/s (%.1f KB/s) | ro=%.1f/s "
		             "gpu=%.1f/s opened=%.1f/s inval=%.1f/s fallback=%.1f/s | checked %llu wrong "
		             "%llu\n",
		             s.fast_writes_libc_calls.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_libc_bytes.exchange(0, std::memory_order_relaxed) / 1024.0 / seconds,
		             s.fast_writes_agc_calls.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_agc_bytes.exchange(0, std::memory_order_relaxed) / 1024.0 / seconds,
		             s.fast_writes_ro.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_gpu.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_opened.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_invalidated.exchange(0, std::memory_order_relaxed) / seconds,
		             s.fast_writes_fallback.exchange(0, std::memory_order_relaxed) / seconds,
		             static_cast<unsigned long long>(s.fast_writes_checked.load()),
		             static_cast<unsigned long long>(s.fast_writes_wrong.load()));
		const auto skin_bytes = static_cast<double>(s.skin_bytes.exchange(0, std::memory_order_relaxed));
		std::fprintf(out,
		             "  SKIN_MATRICES: at once %.1f/s (%.1f KB/s, %.0f stores/s of the game), to open "
		             "pages %.1f/s, fallback %.1f/s, refused %.1f/s | checked %llu wrong %llu\n",
		             s.skin_writes.exchange(0, std::memory_order_relaxed) / seconds,
		             skin_bytes / 1024.0 / seconds, skin_bytes / 16.0 / seconds,
		             s.skin_open.exchange(0, std::memory_order_relaxed) / seconds,
		             s.skin_fallback.exchange(0, std::memory_order_relaxed) / seconds,
		             s.skin_refused.exchange(0, std::memory_order_relaxed) / seconds,
		             static_cast<unsigned long long>(s.skin_checked.load()),
		             static_cast<unsigned long long>(s.skin_wrong.load()));
		if (std::ranges::any_of(s.cpu_only_checks, [](const auto& count) { return count != 0; })) {
			std::fprintf(out,
			             "  EMITTER_LOADS so far, different of compared: size %llu of %llu | "
			             "size again %llu of %llu | first slot %llu of %llu\n",
			             static_cast<unsigned long long>(s.cpu_only_wrong[0].load()),
			             static_cast<unsigned long long>(s.cpu_only_checks[0].load()),
			             static_cast<unsigned long long>(s.cpu_only_wrong[1].load()),
			             static_cast<unsigned long long>(s.cpu_only_checks[1].load()),
			             static_cast<unsigned long long>(s.cpu_only_wrong[2].load()),
			             static_cast<unsigned long long>(s.cpu_only_checks[2].load()));
		}
		std::fprintf(out,
		             "  LOADS_IN_PLACE: %.1f/s of %.1f/s read faults on GPU data (bulk %.1f/s) | "
		             "checked %llu wrong %llu\n",
		             s.host_loads.exchange(0, std::memory_order_relaxed) / seconds,
		             s.host_load_faults.exchange(0, std::memory_order_relaxed) / seconds,
		             s.host_load_bulk.exchange(0, std::memory_order_relaxed) / seconds,
		             static_cast<unsigned long long>(s.host_load_checks.load()),
		             static_cast<unsigned long long>(s.host_load_wrong.load()));
		std::fprintf(out,
		             "    stores past closed pages after repeated faults: %.1f/s | copy loops: pages "
		             "opened together %.1f/s, stored in place %.1f/s | compute queues released during a "
		             "graphics list %.1f/s | GPU thread asleep for labels %.1f/s, %.1f ms/s, "
		             "labels seen by watching %.1f/s\n",
		             s.stores_past.exchange(0, std::memory_order_relaxed) / seconds,
		             s.loops_opened.exchange(0, std::memory_order_relaxed) / seconds,
		             s.loops_in_place.exchange(0, std::memory_order_relaxed) / seconds,
		             s.waits_released.exchange(0, std::memory_order_relaxed) / seconds,
		             s.label_sleeps.exchange(0, std::memory_order_relaxed) / seconds,
		             s.label_sleep_ns.exchange(0, std::memory_order_relaxed) / 1e6 / seconds,
		             s.labels_seen.exchange(0, std::memory_order_relaxed) / seconds);
		const auto traced = s.rays_traced.exchange(0, std::memory_order_relaxed);
		const auto partly = s.rays_partly.exchange(0, std::memory_order_relaxed);
		const auto walked = s.rays_walked.exchange(0, std::memory_order_relaxed);
		const auto left   = s.rays_left.exchange(0, std::memory_order_relaxed);
		const auto fresh  = s.rays_new.exchange(0, std::memory_order_relaxed);
		const auto change = s.rays_changed.exchange(0, std::memory_order_relaxed);
		const auto other  = s.rays_other.exchange(0, std::memory_order_relaxed);
		if (const auto calls = static_cast<double>(traced + partly + walked); calls != 0) {
			std::fprintf(out,
			             "  RAY_TRACING: %.0f dispatches read back: %.1f%% traced in hardware, %.1f%% but "
			             "for %.1f instances, %.1f%% walked in software | instances without a structure "
			             "per dispatch: new %.2f changed %.2f other %.2f\n",
			             calls, 100.0 * traced / calls, 100.0 * partly / calls,
			             partly != 0 ? static_cast<double>(left) / partly : 0.0, 100.0 * walked / calls,
			             fresh / calls, change / calls, other / calls);
			if (const auto held = s.rays_held.exchange(0, std::memory_order_relaxed); held != 0) {
				std::fprintf(out, "    structures checked: %llu, wrong %llu\n",
				             static_cast<unsigned long long>(held),
				             static_cast<unsigned long long>(s.rays_held_wrong.exchange(0)));
			}
		}
		std::vector<std::pair<uint32_t, uint64_t>> top;
		for (const auto& [block, count]: HostStoreSites()) {
			top.emplace_back(count.first + count.second, block);
		}
		std::ranges::sort(top, std::greater {});
		top.resize(std::min<size_t>(top.size(), 12));
		std::fprintf(out, "    by 64K block (beside GPU-written bytes / over them):");
		for (const auto& [count, block]: top) {
			const auto& [beside, over] = HostStoreSites()[block];
			std::fprintf(out, " 0x%llx %u/%u", static_cast<unsigned long long>(block << 16u), beside,
			             over);
		}
		std::fprintf(out, "\n");
		HostStoreSites().clear();
	}
	constexpr double MB = 1024.0 * 1024.0;
	std::fprintf(out,
	             "  GPU_SRT_WORDS: %.1f/s copied without a wait | peaks since start: upload %.1f "
	             "MB/frame, LDS %.1f MB, tiler scratch %.1f MB\n",
	             s.gpu_srt_words.exchange(0, std::memory_order_relaxed) / seconds,
	             s.upload_frame_peak.load(std::memory_order_relaxed) / MB,
	             s.lds_peak.load(std::memory_order_relaxed) / MB,
	             s.scratch_peak.load(std::memory_order_relaxed) / MB);
	const auto exceptions = s.srt_load_exceptions.exchange(0, std::memory_order_relaxed);
	const auto calls      = s.srt_load_calls.exchange(0, std::memory_order_relaxed);
	const auto frames     = static_cast<double>(std::max<uint64_t>(gc, 1));
	std::fprintf(out, "  SRT_LOADS of closed pages or null per frame: direct=%.1f exceptions=%.1f\n",
	             static_cast<double>(calls - std::min(calls, exceptions)) / frames,
	             static_cast<double>(exceptions) / frames);
	std::fprintf(out,
	             "  GUEST_READBACKS: of bytes only beside GPU-written ones %.1f/s, of writes not yet "
	             "submitted %.1f/s, served inside a packet %.1f/s, joined another copy %.1f/s, waited for a later write to "
	             "the page than to the bytes read %.1f/s\n",
	             s.readbacks_beside.exchange(0, std::memory_order_relaxed) / seconds,
	             s.readbacks_recorded.exchange(0, std::memory_order_relaxed) / seconds,
	             s.readbacks_inside.exchange(0, std::memory_order_relaxed) / seconds,
	             s.readbacks_joined.exchange(0, std::memory_order_relaxed) / seconds,
	             s.readbacks_page_later.exchange(0, std::memory_order_relaxed) / seconds);
	auto&                                                            history = GetWriteHistory();
	std::vector<std::pair<uint32_t, decltype(history.reads)::const_iterator>> readers;
	for (auto it = history.reads.cbegin(); it != history.reads.cend(); ++it) {
		readers.emplace_back(it->second.count, it);
	}
	std::ranges::sort(readers, std::greater {}, &decltype(readers)::value_type::first);
	readers.resize(std::min<size_t>(readers.size(), 8));
	constexpr const char* writer_names[] {"unknown", "shader", "fill", "copy", "image", "merge"};
	std::fprintf(out, "  GPU_THREAD_READS by writer:\n");
	for (const auto& [count, it]: readers) {
		const auto& [reason, writer, hash, reader, uses] = it->first;
		std::fprintf(out,
		             "    %-16s <- %s 0x%016llx x%u (unchanged %u, repeated %u) last 0x%llx of a %.1f KB write | "
		             "read by 0x%016llx as%s%s%s%s%s%s%s\n",
		             WaitReasonName(reason), writer_names[static_cast<size_t>(writer)],
		             static_cast<unsigned long long>(hash), count, it->second.unchanged, it->second.repeated,
		             static_cast<unsigned long long>(it->second.vaddr), it->second.size / 1024.0,
		             static_cast<unsigned long long>(reader), (uses & 1u) != 0 ? " pointer" : "",
		             (uses & 2u) != 0 ? " condition" : "", (uses & 4u) != 0 ? " descriptor" : "",
		             (uses & 8u) != 0 ? " selector" : "", (uses & 16u) != 0 ? " computed" : "",
		             (uses & 32u) != 0 ? " zero test" : "",
		             uses == 0 ? " table or arguments" : "");
	}
	history.reads.clear();
	std::fprintf(out,
	             "  COND_EXEC on GPU data: x%u, without effect %u, skipped %u | queue suspended "
	             "%.1f ms/s\n",
	             history.cond_exec.count, history.cond_exec.no_effect, history.cond_exec.skipped,
	             std::chrono::duration<double, std::milli>(
	                 std::exchange(history.cond_exec.waited, {})).count() / seconds);
	history.cond_exec.count = history.cond_exec.no_effect = history.cond_exec.skipped = 0;
	std::fprintf(out, "  SUSPENDED_QUEUES for GPU-written words:");
	for (size_t i = 0; i < history.suspended.size(); ++i) {
		auto& queue = history.suspended[i];
		const auto ms = [&](auto& time) {
			return std::chrono::duration<double, std::milli>(std::exchange(time, {})).count() / seconds;
		};
		const auto waited = ms(queue.waited), idle = ms(queue.idle);
		std::fprintf(out, "%s x%u %.1f ms/s, nothing else to do x%u %.1f ms/s",
		             i == 0 ? " graphics" : " | async compute", std::exchange(queue.count, 0), waited,
		             std::exchange(queue.starved, 0), idle);
	}
	std::fprintf(out, "\n");
	std::vector<std::pair<std::chrono::steady_clock::duration, decltype(history.suspended_reads)::const_iterator>> waits;
	for (auto it = history.suspended_reads.cbegin(); it != history.suspended_reads.cend(); ++it) {
		waits.emplace_back(it->second.waited, it);
	}
	std::ranges::sort(waits, std::greater {}, &decltype(waits)::value_type::first);
	waits.resize(std::min<size_t>(waits.size(), 12));
	for (const auto& [waited, it]: waits) {
		const auto& [async, reader, writer, hash] = it->first;
		const auto& read                          = it->second;
		std::fprintf(out,
		             "    %s 0x%016llx <- %s 0x%016llx: x%u %.1f ms/s, unfinished x%u, last 0x%llx+%llu as%s%s%s%s%s%s%s\n",
		             async ? "async compute" : "graphics", static_cast<unsigned long long>(reader),
		             writer_names[static_cast<size_t>(writer)], static_cast<unsigned long long>(hash), read.count,
		             std::chrono::duration<double, std::milli>(waited).count() / seconds, read.unfinished,
		             static_cast<unsigned long long>(read.vaddr), static_cast<unsigned long long>(read.size),
		             (read.uses & 1u) != 0 ? " pointer" : "", (read.uses & 2u) != 0 ? " condition" : "",
		             (read.uses & 4u) != 0 ? " descriptor" : "", (read.uses & 8u) != 0 ? " selector" : "",
		             (read.uses & 16u) != 0 ? " computed" : "", (read.uses & 32u) != 0 ? " zero test" : "",
		             read.uses == 0 ? " table or arguments" : "");
	}
	history.suspended_reads.clear();
	std::fprintf(out, "  COMMAND_PROCESSOR_READS of GPU data:");
	for (const auto& [opcode, read]: history.cp_reads) {
		std::fprintf(out, " op 0x%02x x%u last 0x%llx", opcode, read.first,
		             static_cast<unsigned long long>(read.second));
	}
	history.cp_reads.clear();
	std::fprintf(out,
	             "\n  COMPUTE per frame: dispatches=%.1f (not ordered by the guest %.1f) overlapped=%.1f "
	             "(only the guest's order allowed %.1f), image barriers among them=%.1f (before the section "
	             "could go %.1f; of all %.1f outside of heaps %.1f) | barriers by cause:",
	             s.compute_dispatches.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_unordered.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_overlaps.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_guest_overlaps.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_image_barriers.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_image_barriers_early.exchange(0, std::memory_order_relaxed) / frames,
	             s.image_barriers.exchange(0, std::memory_order_relaxed) / frames,
	             s.image_barriers_early.exchange(0, std::memory_order_relaxed) / frames);
	for (size_t i = 0; i < kComputeBarrierNames.size(); ++i) {
		std::fprintf(out, " %s=%.1f", kComputeBarrierNames[i],
		             s.compute_barriers[i].exchange(0, std::memory_order_relaxed) / frames);
	}
	std::fprintf(out, " | of them one with that of a copy=%.1f, more before writers=%.1f | address readers "
	             "overlapped with image writers=%.1f",
	             s.compute_joint_barriers.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_write_barriers.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_address_overlaps.exchange(0, std::memory_order_relaxed) / frames);
	std::fprintf(out,
	             "\n  FRONT_COPIES per frame: uploads ahead=%.1f, in place over GPU writes=%.1f, sections begun "
	             "within a submission=%.1f (no signal since the last %.1f), word copies ahead=%.1f | changed under a "
	             "binding %llu",
	             s.uploads_first.exchange(0, std::memory_order_relaxed) / frames,
	             s.uploads_over_writes.exchange(0, std::memory_order_relaxed) / frames,
	             s.front_sections.exchange(0, std::memory_order_relaxed) / frames,
	             s.front_unsignalled.exchange(0, std::memory_order_relaxed) / frames,
	             s.words_first.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.front_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out, "\n  UPLOADS per frame by what asked for them (sections begun for them, MB):");
	constexpr std::array<const char*, static_cast<size_t>(UploadFor::Count)> upload_uses {
	    "page sync", "a binding", "stores beside GPU-written bytes"};
	for (size_t use = 0; use < upload_uses.size(); ++use) {
		auto& sum = s.uploads_for[use];
		std::fprintf(out, " %s %.1f (%.1f, %.2f)%s", upload_uses[use],
		             sum.uploads.exchange(0, std::memory_order_relaxed) / frames,
		             sum.sections.exchange(0, std::memory_order_relaxed) / frames,
		             sum.bytes.exchange(0, std::memory_order_relaxed) / frames / (1024.0 * 1024.0),
		             use + 1 < upload_uses.size() ? " |" : "");
	}
	std::fprintf(out,
	             "\n  UPLOAD_JOBS per frame: elsewhere %.1f jobs %.2f MB, on the GPU thread %.1f %.2f MB | "
	             "the GPU thread waited %.2f times %.0f ns, the recording thread %.2f times %.0f ns | "
	             "changed before the submission %llu",
	             s.upload_jobs.exchange(0, std::memory_order_relaxed) / frames,
	             s.upload_job_bytes.exchange(0, std::memory_order_relaxed) / frames / (1024.0 * 1024.0),
	             s.upload_inline.exchange(0, std::memory_order_relaxed) / frames,
	             s.upload_inline_bytes.exchange(0, std::memory_order_relaxed) / frames / (1024.0 * 1024.0),
	             s.upload_gpu_waits.exchange(0, std::memory_order_relaxed) / frames,
	             s.upload_gpu_wait_ns.exchange(0, std::memory_order_relaxed) / frames,
	             s.upload_recorder_waits.exchange(0, std::memory_order_relaxed) / frames,
	             s.upload_recorder_wait_ns.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.upload_wrong.load(std::memory_order_relaxed)));
	if (s.upload_queue_packages.load(std::memory_order_relaxed) != 0 ||
	    s.upload_queue_full.load(std::memory_order_relaxed) != 0) {
		std::fprintf(out,
		             "\n  UPLOAD_QUEUE per frame: %.1f packages %.2f MB, no room for %.1f | submissions that found "
		             "them done %.1f, that did not %.1f | checked %llu, wrong %llu",
		             s.upload_queue_packages.exchange(0, std::memory_order_relaxed) / frames,
		             s.upload_queue_bytes.exchange(0, std::memory_order_relaxed) / frames / (1024.0 * 1024.0),
		             s.upload_queue_full.exchange(0, std::memory_order_relaxed) / frames,
		             s.upload_queue_passed.exchange(0, std::memory_order_relaxed) / frames,
		             s.upload_queue_waited.exchange(0, std::memory_order_relaxed) / frames,
		             static_cast<unsigned long long>(s.upload_queue_checked.load(std::memory_order_relaxed)),
		             static_cast<unsigned long long>(s.upload_queue_wrong.load(std::memory_order_relaxed)));
	}
	if (s.early_made.load(std::memory_order_relaxed) != 0 ||
	    std::ranges::any_of(s.early_refused, [](const auto& count) { return count.load() != 0; })) {
		const auto checked = s.early_checked_loads.exchange(0, std::memory_order_relaxed);
		const auto refused = [&](size_t why) {
			return static_cast<double>(s.early_refused[why].exchange(0, std::memory_order_relaxed)) / frames;
		};
		std::fprintf(out,
		             "\n  EARLY_RESULTS per frame: %.2f made, loads that took them %.2f, waited %.3f ms | not made as an "
		             "input buffer was not the processor's %.2f, an image not settled %.2f, one of the heap %.2f, the "
		             "output read or in parts of words %.2f, no pipeline %.2f, no room %.2f | checked: %.2f loads, the usual bytes came %.2f "
		             "ms later each | since the start: wrong loads %llu, ranges compared %llu, wrong %llu, "
		             "without a word written %llu, words %llu, of them left alone %llu",
		             s.early_made.exchange(0, std::memory_order_relaxed) / frames,
		             s.early_loads.exchange(0, std::memory_order_relaxed) / frames,
		             static_cast<double>(s.early_wait_ns.exchange(0, std::memory_order_relaxed)) / 1e6 / frames,
		             refused(0), refused(1), refused(2), refused(3), refused(4), refused(5), checked / frames,
		             static_cast<double>(s.early_later_ns.exchange(0, std::memory_order_relaxed)) / 1e6 /
		                 std::max(static_cast<double>(checked), 1.0),
		             static_cast<unsigned long long>(s.early_wrong_loads.load(std::memory_order_relaxed)),
		             static_cast<unsigned long long>(s.early_compared.load(std::memory_order_relaxed)),
		             static_cast<unsigned long long>(s.early_wrong.load(std::memory_order_relaxed)),
		             static_cast<unsigned long long>(s.early_missed.load(std::memory_order_relaxed)),
		             static_cast<unsigned long long>(s.early_words.load(std::memory_order_relaxed)),
		             static_cast<unsigned long long>(s.early_untouched.load(std::memory_order_relaxed)));
	}
	std::fprintf(out,
	             "\n  ADDRESS_READERS per frame, without looking for uploads again=%.1f (after another "
	             "command %.1f, pages waited then %.1f), and the barriers after them:",
	             s.compute_bda_reused.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_bda_kept.exchange(0, std::memory_order_relaxed) / frames,
	             s.compute_bda_late.exchange(0, std::memory_order_relaxed) / frames);
	for (const auto& [shader, reader]: history.address_readers) {
		std::fprintf(out, " [%016llx x%.1f overlapped %.1f;", static_cast<unsigned long long>(shader),
		             reader.count / frames, reader.overlapped / frames);
		for (size_t i = 0; i < kComputeBarrierNames.size(); ++i) {
			if (reader.barriers[i] != 0) {
				std::fprintf(out, " %s %.1f", kComputeBarrierNames[i], reader.barriers[i] / frames);
			}
		}
		std::fprintf(out, "]");
	}
	history.address_readers.clear();
	const auto print_syncs = [&](const WriteHistory::BdaSyncs& syncs) {
		std::fprintf(out, " x%.1f (with pages %.1f) %.2f ms", syncs.count / frames,
		             syncs.filled / frames,
		             std::chrono::duration<double, std::milli>(syncs.time).count() / frames);
	};
	std::fprintf(out, "\n  BDA_SYNCS per frame by what came before:");
	constexpr std::array bda_causes {"submission", "WAIT_REG_MEM", "semaphore", "other packet",
	                                 "nothing"};
	for (size_t i = 0; i < bda_causes.size(); ++i) {
		std::fprintf(out, "%s %s", i == 0 ? "" : " |", bda_causes[i]);
		print_syncs(history.bda_syncs[i]);
	}
	std::vector<std::pair<uint32_t, WriteHistory::BdaSyncs>> packets(history.bda_packets.begin(),
	                                                                 history.bda_packets.end());
	std::ranges::sort(packets, std::greater {}, [](const auto& entry) { return entry.second.count; });
	packets.resize(std::min<size_t>(packets.size(), 5));
	std::fprintf(out, "\n    other packets:");
	for (const auto& [opcode, syncs]: packets) {
		std::fprintf(out, " [op 0x%02x", opcode);
		print_syncs(syncs);
		std::fprintf(out, "]");
	}
	std::fprintf(out, "\n    in all: closing pages %.2f ms, %.1f copies, %.2f MB, buffers joined with the one before %.1f",
	             static_cast<double>(s.bda_close_ns.exchange(0, std::memory_order_relaxed)) / 1e6 / frames,
	             s.bda_upload_copies.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<double>(s.bda_upload_bytes.exchange(0, std::memory_order_relaxed)) / 1048576.0 / frames,
	             s.bda_buffers_joined.exchange(0, std::memory_order_relaxed) / frames);
	std::fprintf(out,
	             " | of the closing: %.1f protection calls %.2f ms, waiting for page locks %.2f ms, for tracker "
	             "locks %.2f ms",
	             s.bda_protects.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<double>(s.bda_protect_ns.exchange(0, std::memory_order_relaxed)) / 1e6 / frames,
	             static_cast<double>(s.bda_lock_ns.exchange(0, std::memory_order_relaxed)) / 1e6 / frames,
	             static_cast<double>(s.bda_tracker_lock_ns.exchange(0, std::memory_order_relaxed)) / 1e6 / frames);
	history.bda_syncs = {};
	history.bda_packets.clear();
	std::fprintf(out,
	             "\n  GPU_COUNTS: draw counts read by the GPU=%.1f/s instance counts=%.1f/s\n",
	             s.gpu_draw_counts.exchange(0, std::memory_order_relaxed) / seconds,
	             s.gpu_instance_counts.exchange(0, std::memory_order_relaxed) / seconds);
	std::fprintf(out,
	             "  DISPATCH_RUNS per frame: noted %.1f, prepared by other threads %.1f, wrong %llu | flushes "
	             "within runs, also of draws, %.1f\n",
	             s.dispatches_noted.exchange(0, std::memory_order_relaxed) / frames,
	             s.dispatches_prepared.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.dispatches_wrong.load(std::memory_order_relaxed)),
	             s.run_flushes.exchange(0, std::memory_order_relaxed) / frames);
	std::fprintf(out,
	             "  READBACK_RUNS per frame, of programs that wait for GPU words: noted %.1f, prepared by the GPU "
	             "thread after all %.1f, waited there for unfinished work %.2f | last shader without a module "
	             "0x%016llx",
	             s.readbacks_noted.exchange(0, std::memory_order_relaxed) / frames,
	             s.readbacks_unprepared.exchange(0, std::memory_order_relaxed) / frames,
	             s.readbacks_waited.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.missed_module.load(std::memory_order_relaxed)));
	for (const auto& [shader, run]: history.readback_runs) {
		std::fprintf(out,
		             " [%016llx prepared ahead %.1f of %.1f noted; one by one %.1f after a late read, %.1f for "
		             "other reasons; late reads %.2f]",
		             static_cast<unsigned long long>(shader), run.prepared / frames, run.noted / frames,
		             run.held / frames, run.others / frames, run.late / frames);
	}
	history.readback_runs.clear();
	std::fprintf(out, "\n");
	std::fprintf(out,
	             "  LOOK_AHEAD stages per frame: images used %.1f, looked at one by one %.1f | buffers used %.1f, "
	             "searched again %.1f | wrong %llu\n",
	             s.ahead_images.exchange(0, std::memory_order_relaxed) / frames,
	             s.ahead_images_checked.exchange(0, std::memory_order_relaxed) / frames,
	             s.ahead_buffers.exchange(0, std::memory_order_relaxed) / frames,
	             s.ahead_buffers_checked.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.ahead_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out,
	             "  FINISHED_BUFFERS per frame: used %.1f, not finished %.1f, vertex buffers of draws %.1f | stored to "
	             "since %.1f, wrong %llu\n",
	             s.finished_buffers.exchange(0, std::memory_order_relaxed) / frames,
	             s.unfinished_buffers.exchange(0, std::memory_order_relaxed) / frames,
	             s.finished_vertices.exchange(0, std::memory_order_relaxed) / frames,
	             s.finished_stored.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.finished_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out, "  JOINED_WRITES per frame: %.1f buffers noted as %.1f ranges | wrong %llu\n",
	             s.writes_joined.exchange(0, std::memory_order_relaxed) / frames,
	             s.write_joins.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.joins_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out, "  TEXTURE_LOOKUPS per frame: kept from an earlier draw %.1f, done %.1f, refused as no texture %.2f\n",
	             s.textures_kept.exchange(0, std::memory_order_relaxed) / frames,
	             s.textures_resolved.exchange(0, std::memory_order_relaxed) / frames,
	             s.textures_refused.exchange(0, std::memory_order_relaxed) / frames);
	static uint64_t fills_dcc_before = 0;
	const auto      fills_dcc        = s.image_fills_dcc.load(std::memory_order_relaxed);
	std::fprintf(out,
	             "  IMAGE_FILLS per frame: cleared instead of a dispatch %.2f, instead of a load %.2f and by DCC "
	             "blocks %.2f, %.2f MB not loaded | missed: loaded after all %.2f, part of an image or other "
	             "layout %.2f | checked %llu, wrong %llu in all\n",
	             s.image_fills_consumed.exchange(0, std::memory_order_relaxed) / frames,
	             s.image_fills_cleared.exchange(0, std::memory_order_relaxed) / frames,
	             (fills_dcc - std::exchange(fills_dcc_before, fills_dcc)) / frames,
	             static_cast<double>(s.image_fill_bytes.exchange(0, std::memory_order_relaxed)) / 1048576.0 /
	                 frames,
	             s.image_fills_loaded.exchange(0, std::memory_order_relaxed) / frames,
	             s.image_fills_other.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.image_fills_checked.load(std::memory_order_relaxed)),
	             static_cast<unsigned long long>(s.image_fills_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out,
	             "  DRAW_RUNS per frame: noted %.1f, prepared by other threads %.1f, with the last draw's pipeline "
	             "%.1f, wrong %llu | with "
	             "dispatches: fetched ahead %.1f, waited for a thread %.1f times, %.3f ms, longest %.3f ms | "
	             "indirect draws noted %.1f, done at once %.1f\n",
	             s.draws_noted.exchange(0, std::memory_order_relaxed) / frames,
	             s.draws_prepared.exchange(0, std::memory_order_relaxed) / frames,
	             s.pipelines_kept.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.draws_wrong.load(std::memory_order_relaxed)),
	             s.fetched_ahead.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_waits.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_wait_ns.exchange(0, std::memory_order_relaxed) / 1e6 / frames,
	             static_cast<double>(s.run_wait_peak.exchange(0, std::memory_order_relaxed)) / 1e6,
	             s.indirect_noted.exchange(0, std::memory_order_relaxed) / frames,
	             s.indirect_at_once.exchange(0, std::memory_order_relaxed) / frames);
	std::fprintf(out, "  LIST_WAITS from ready to begun, by guest queue, per frame x ms each:");
	for (size_t queue = 0; queue < s.list_waits.size(); ++queue) {
		const auto waits = s.list_waits[queue].exchange(0, std::memory_order_relaxed);
		const auto ns    = s.list_wait_ns[queue].exchange(0, std::memory_order_relaxed);
		if (waits != 0) {
			std::fprintf(out, " q%zu %.2f x %.2f |", queue, static_cast<double>(waits) / frames,
			             static_cast<double>(ns) / 1e6 / static_cast<double>(waits));
		}
	}
	std::fprintf(out, " graphics list left at once for what the processor reads %.2f, submitted at its label %.2f\n",
	             s.processor_yields.exchange(0, std::memory_order_relaxed) / frames,
	             s.processor_submits.exchange(0, std::memory_order_relaxed) / frames);
	std::fprintf(out,
	             "  CARD_FEED per frame: submitted before a long pass %.2f, at a change of pass %.2f, while the last submission ran %.2f | "
	             "graphics list left for a compute list %.2f, right behind a noted run %.2f, after 2 ms for one that "
	             "stays on the graphics queue %.2f | full runs recorded in part %.2f | evictions %.3f ms, late %.2f, at "
	             "once for a full card %.2f | prepared ones kept past a change of the memory map %.1f\n",
	             s.submits_before_pass.exchange(0, std::memory_order_relaxed) / frames,
	             s.submits_between_passes.exchange(0, std::memory_order_relaxed) / frames,
	             s.submits_ahead.exchange(0, std::memory_order_relaxed) / frames,
	             s.list_yields.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_yields.exchange(0, std::memory_order_relaxed) / frames,
	             s.long_waits.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_parts.exchange(0, std::memory_order_relaxed) / frames,
	             s.evict_ns.exchange(0, std::memory_order_relaxed) / 1e6 / frames,
	             s.evicts_late.exchange(0, std::memory_order_relaxed) / frames,
	             s.evicts_at_once.exchange(0, std::memory_order_relaxed) / frames,
	             s.runs_past_mapping.exchange(0, std::memory_order_relaxed) / frames);
	for (size_t kind = 0; kind < s.run_misses.size(); ++kind) {
		std::fprintf(out, "    %s not prepared, per frame:", kind == 0 ? "draws" : "dispatches");
		for (size_t why = 0; why < kRunMissNames.size(); ++why) {
			std::fprintf(out, "%s %s %.1f", why == 0 ? "" : " |", kRunMissNames[why],
			             s.run_misses[kind][why].exchange(0, std::memory_order_relaxed) / frames);
		}
		std::fprintf(out, "\n");
		auto& by_opcode = GetWriteHistory().run_ends[kind];
		std::vector<std::pair<uint32_t, WriteHistory::RunEnds>> ends(by_opcode.begin(), by_opcode.end());
		std::ranges::sort(ends, std::greater {}, [](const auto& entry) { return entry.second.in_short; });
		ends.resize(std::min<size_t>(ends.size(), 6));
		std::fprintf(out, "    runs of %s, per frame, by the packet that ended them:", kind == 0 ? "draws" : "dispatches");
		for (const auto& [opcode, end]: ends) {
			std::fprintf(out, " [op 0x%02x x%.1f, short ones %.1f with %.1f in them, of a single one %.1f]", opcode,
			             end.runs / frames, end.short_runs / frames, end.in_short / frames, end.alone / frames);
		}
		std::fprintf(out, "\n");
		by_opcode.clear();
		const auto  waits = std::exchange(GetWriteHistory().wait_ends[kind], {});
		const auto  state = [&](WriteHistory::WaitState which) { return waits.states[static_cast<size_t>(which)] / frames; };
		using enum WriteHistory::WaitState;
		std::fprintf(out,
		             "      by a WAIT_REG_MEM that held already: through a noted label %.1f, through memory %.1f (not "
		             "after all, or held back for the compute queue %.2f) | not yet %.1f, compute queue behind %.1f, "
		             "unknown %.1f | behind those that held: %.1f runs of the same kind, %.1f of the other, with %.1f draws (%.1f in short runs) and %.1f dispatches "
		             "(%.1f)\n",
		             state(ByStore), state(ByMemory), waits.wrong / frames, state(Open), state(ComputeBehind),
		             state(Unknown), waits.same_kind / frames, waits.other_kind / frames, waits.items[0] / frames,
		             waits.in_short[0] / frames, waits.items[1] / frames, waits.in_short[1] / frames);
	}
	std::fprintf(out,
	             "    labels and short stores within runs, per frame: %.1f, ended a run for a queue that waits %.1f, "
	             "draws prepared again as one went to their vertex tables %.1f | register lists read early %.1f, of "
	             "them changed %.1f\n",
	             s.run_stores.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_stores_awaited.exchange(0, std::memory_order_relaxed) / frames,
	             s.old_vertex_tables.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_early_lists.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_drops.exchange(0, std::memory_order_relaxed) / frames);
	std::fprintf(out,
	             "    runs past waits, per frame: %.1f waits, %.1f lists read behind one or a flush, gone back %.2f times "
	             "with %.1f noted ones dropped\n",
	             s.run_waits_noted.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_lists_behind.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_goes_back.exchange(0, std::memory_order_relaxed) / frames,
	             s.run_dropped.exchange(0, std::memory_order_relaxed) / frames);
	std::fprintf(out,
	             "  BUFFER_LOOKUPS of reads per frame: by a noted one %.1f, without %.1f, of them with the place "
	             "taken by another page %.1f\n",
	             s.lookups_used.exchange(0, std::memory_order_relaxed) / frames,
	             s.lookups_done.exchange(0, std::memory_order_relaxed) / frames,
	             s.lookups_taken.exchange(0, std::memory_order_relaxed) / frames);
	std::fprintf(out, "  DRAW_BUFFERS: draws bound again after a new buffer %llu, with one made for a target %llu\n",
	             static_cast<unsigned long long>(s.draws_rebound.exchange(0, std::memory_order_relaxed)),
	             static_cast<unsigned long long>(s.draws_outdated.exchange(0, std::memory_order_relaxed)));
	std::fprintf(out,
	             "  GPU_CLOSES per frame: %.1f ranges closed for GPU writes, %.1f if each submission "
	             "closed its own at once | PLAIN_READS: %.1f, wrong %llu\n",
	             s.gpu_closes.exchange(0, std::memory_order_relaxed) / frames,
	             s.gpu_close_runs.exchange(0, std::memory_order_relaxed) / frames,
	             s.plain_reads.exchange(0, std::memory_order_relaxed) / frames,
	             static_cast<unsigned long long>(s.plain_reads_wrong.load(std::memory_order_relaxed)));
	std::fprintf(out,
	             "  HOT_PAGES: %llu pages, %.1f copies/s ahead of reads | no longer copied as nobody was seen to wait "
	             "%.1f/s, of them read again soon %.1f/s\n",
	             static_cast<unsigned long long>(s.hot_pages.load(std::memory_order_relaxed)),
	             s.hot_copies.exchange(0, std::memory_order_relaxed) / seconds,
	             s.hot_cooled.exchange(0, std::memory_order_relaxed) / seconds,
	             s.hot_returned.exchange(0, std::memory_order_relaxed) / seconds);
	const auto copy_waits = s.finished_waits.exchange(0, std::memory_order_relaxed);
	std::fprintf(out,
	             "  TRANSFER_SUBMITS: of finished writes %.1f/s, waited for %.1f/s, avg %.3f ms, longest "
	             "%.2f ms | of unfinished writes %.1f/s, held up and passed by %.1f/s | on their own "
	             "thread %.1f/s, %.1f ms/s, wrong %llu\n",
	             s.finished_copies.exchange(0, std::memory_order_relaxed) / seconds, copy_waits / seconds,
	             s.finished_wait_ns.exchange(0, std::memory_order_relaxed) / 1e6 /
	                 static_cast<double>(std::max<uint64_t>(copy_waits, 1)),
	             s.finished_wait_peak.exchange(0, std::memory_order_relaxed) / 1e6,
	             s.unfinished_copies.exchange(0, std::memory_order_relaxed) / seconds,
	             s.held_up_copies.exchange(0, std::memory_order_relaxed) / seconds,
	             s.transfer_thread_submits.exchange(0, std::memory_order_relaxed) / seconds,
	             s.transfer_thread_ns.exchange(0, std::memory_order_relaxed) / 1e6 / seconds,
	             static_cast<unsigned long long>(s.transfer_wrong.load(std::memory_order_relaxed)));
	std::vector<std::pair<uint32_t, std::pair<uint64_t, WaitReason>>> top;
	for (const auto& [site, count]: ReadbackSites()) {
		top.emplace_back(count, site);
	}
	std::fprintf(out, "  READBACK_SITES (%zu 64K blocks):", top.size());
	std::ranges::sort(top, std::greater {});
	top.resize(std::min<size_t>(top.size(), 8));
	for (const auto& [count, site]: top) {
		std::fprintf(out, " 0x%llx/%s x%u", static_cast<unsigned long long>(site.first << 16u),
		             WaitReasonName(site.second), count);
	}
	std::fprintf(out, "\n");
	ReadbackSites().clear();
}

} // namespace Libs::Graphics::PerfDiag

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PERFDIAG_H_
