#include "graphics/host_gpu/renderer/commandScheduler.h"

#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
#include "graphics/gpu_v2/adapter/gpuV2Adapter.h"
#endif

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/frameLatency.h"
#include "common/guestPause.h"
#include "common/longFrames.h"
#include "graphics/guest_gpu/burnProbe.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/uploadQueue.h"
#include "graphics/host_gpu/renderer/earlyResults.h"
#include "graphics/host_gpu/renderer/cardBurn.h"
#include "graphics/host_gpu/renderer/chunkTrace.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandTimes.h"
#include "graphics/host_gpu/renderer/dispatchRepeats.h"
#include "graphics/host_gpu/renderer/passProbe.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/turns.h"
#include "graphics/host_gpu/renderer/waitLog.h"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <type_traits>
#include <utility>

namespace Libs::Graphics {

namespace {

[[nodiscard]] bool ReadSchedulerEnvFlag(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && value[0] != '\0' && value[0] != '0';
}

[[nodiscard]] bool ReadSchedulerEnvFlagOff(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && value[0] == '0';
}

[[nodiscard]] vk::PipelineStageFlags2 ToStageFlags2(vk::PipelineStageFlags stage) {
	return static_cast<vk::PipelineStageFlags2>(
	    static_cast<VkPipelineStageFlags2>(static_cast<VkPipelineStageFlags>(stage)));
}

struct QueuedSubmit {
	GraphicContext*                  graphics;
	void*                            scratch; // CommandScheduler::SubmitScratch*
	SubmitInfo                       submit;
	uint64_t                         tick;
	PageManager*                     pages;
	uint64_t                         closes; // PageManager::Closes() when the commands ended.
	bool                             compute; // On the compute queue.
	// Copies to staging memory that have to be made first, and whether the recording thread submits.
	UploadJobs*                      uploads  = nullptr;
	uint64_t                         upload_jobs = 0;
	bool                             recorded = false;
	// Its transfer that the commands read from, or null.
	UploadQueue*                     queue    = nullptr;
	uint64_t                         transfer = 0;
	Common::FrameLatency::Tag        latency {};
};
static_assert(std::is_trivially_copyable_v<QueuedSubmit>);

} // namespace

// Also called by the CommandRecorder's thread.
void CommandScheduler::QueueSubmit2(const void* data, const vk::CommandBuffer* buffers,
                                    uint32_t count) {
	const Common::LongFrames::Scope submitting(Common::LongFrames::Part::Submit);
	const auto& work = *static_cast<const QueuedSubmit*>(data);
	auto&       scratch = *static_cast<SubmitScratch*>(work.scratch);
	const DispatchRepeats::SlowScope slow("submission", work.tick);
	{
		const DispatchRepeats::SlowScope closing("page closes", work.tick);
		// Once the GPU is done, completion labels tell the guest of what it wrote.
		work.pages->FinishCloses(work.closes);
	}
	if (work.uploads != nullptr) {
		work.uploads->FinishForSubmit(work.upload_jobs, !work.recorded);
	}

	scratch.cmd_infos.clear();
	scratch.cmd_infos.reserve(count);
	for (uint32_t i = 0; i < count; ++i) {
		if (buffers[i] != nullptr) {
			vk::CommandBufferSubmitInfo cmd_info {};
			cmd_info.commandBuffer = buffers[i];
			scratch.cmd_infos.push_back(cmd_info);
		}
	}

	scratch.wait_infos.clear();
	scratch.wait_infos.reserve(work.submit.num_wait_semaphores);
	for (uint32_t i = 0; i < work.submit.num_wait_semaphores; ++i) {
		vk::SemaphoreSubmitInfo wait_info {};
		wait_info.semaphore = work.submit.wait_semaphores[i];
		wait_info.value     = work.submit.wait_ticks[i];
		wait_info.stageMask = ToStageFlags2(work.submit.wait_stages[i]);
		scratch.wait_infos.push_back(wait_info);
	}
	if (work.queue != nullptr) [[unlikely]] {
		work.queue->AddWait(work.transfer, scratch.wait_infos);
	}

	scratch.signal_infos.clear();
	scratch.signal_infos.reserve(work.submit.num_signal_semaphores);
	for (uint32_t i = 0; i < work.submit.num_signal_semaphores; ++i) {
		vk::SemaphoreSubmitInfo signal_info {};
		signal_info.semaphore = work.submit.signal_semaphores[i];
		signal_info.value     = work.submit.signal_ticks[i];
		signal_info.stageMask = vk::PipelineStageFlagBits2::eAllCommands;
		scratch.signal_infos.push_back(signal_info);
	}

	if (work.latency.first) [[unlikely]] {
		Common::FrameLatency::BeforeSubmit(work.latency);
	}
	vk::SubmitInfo2 submit_info {};
	submit_info.waitSemaphoreInfoCount = static_cast<uint32_t>(scratch.wait_infos.size());
	submit_info.pWaitSemaphoreInfos =
	    scratch.wait_infos.empty() ? nullptr : scratch.wait_infos.data();
	submit_info.commandBufferInfoCount = static_cast<uint32_t>(scratch.cmd_infos.size());
	submit_info.pCommandBufferInfos =
	    scratch.cmd_infos.empty() ? nullptr : scratch.cmd_infos.data();
	submit_info.signalSemaphoreInfoCount = static_cast<uint32_t>(scratch.signal_infos.size());
	submit_info.pSignalSemaphoreInfos =
	    scratch.signal_infos.empty() ? nullptr : scratch.signal_infos.data();

	vk::Result result;
	{
		auto&             graphics = *work.graphics;
		Common::LockGuard lock(work.compute ? graphics.ComputeQueueMutex() : graphics.queue_mutex);
		result = (work.compute ? graphics.compute_queue : graphics.queue)
		             .submit2(1, &submit_info, nullptr);
	}
	if (result != vk::Result::eSuccess) {
		EXIT("vkQueueSubmit2 failed: %s, tick=%" PRIu64 ", buffers=%u\n",
		     vk::to_string(result).c_str(), work.tick, count);
	}
	if (work.latency.last) [[unlikely]] {
		Common::FrameLatency::AfterSubmit(work.latency);
	}
}

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;

CommandScheduler::CommandPool::PoolSlot
CommandScheduler::CommandPool::CreateSlot(vk::CommandPoolCreateFlags flags) {
	EXIT_IF(m_queue_family == static_cast<uint32_t>(-1));
	PoolSlot                  slot {};
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = m_queue_family;
	create.flags            = flags;
	const auto result       = m_graphics.device.createCommandPool(&create, nullptr, &slot.pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || slot.pool == nullptr);
	GrowSlot(slot);
	return slot;
}

void CommandScheduler::CommandPool::GrowSlot(PoolSlot& slot) {
	const auto first = slot.buffers.size();
	const auto add   = first == 0 ? InitialSlotBuffers : first;
	slot.buffers.resize(first + add);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = slot.pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(add);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, slot.buffers.data() + first) !=
	        vk::Result::eSuccess);
}

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master,
                                           uint32_t queue_family, bool use_slots, bool recorded)
    : m_graphics(graphics), m_master(master), m_queue_family(queue_family), m_use_slots(use_slots),
      m_recorded(recorded) {
	EXIT_IF(queue_family == static_cast<uint32_t>(-1));
	if (m_use_slots) {
		m_slots.reserve(InitialSlots);
		for (size_t i = 0; i < InitialSlots; ++i) {
			m_slots.push_back(CreateSlot(vk::CommandPoolCreateFlagBits::eTransient));
		}
		return;
	}
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = queue_family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = graphics.device.createCommandPool(&create, nullptr, &m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	if (m_use_slots) {
		for (auto& slot: m_slots) {
			if (slot.pool != nullptr) {
				m_graphics.device.destroyCommandPool(slot.pool, nullptr);
			}
		}
		return;
	}
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
}

size_t CommandScheduler::CommandPool::Grow() {
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

void CommandScheduler::CommandPool::AdvanceFrameSlot(uint64_t submitted_tick) {
	if (!m_use_slots) {
		return;
	}
	auto& current = m_slots[m_active_slot];
	if (current.next == 0) {
		return;
	}
	current.last_tick = std::max(current.last_tick, submitted_tick);

	auto       gpu_tick  = m_master.KnownGpuTick();
	const auto find_free = [this, &gpu_tick]() -> std::optional<size_t> {
		for (size_t offset = 1; offset <= m_slots.size(); ++offset) {
			const size_t candidate = (m_active_slot + offset) % m_slots.size();
			if (m_slots[candidate].last_tick == 0 || gpu_tick >= m_slots[candidate].last_tick) {
				return candidate;
			}
		}
		return std::nullopt;
	};

	auto found = find_free();
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = find_free();
	}
	if (!found) {
		if (m_slots.size() < MaxSlots) {
			m_slots.push_back(CreateSlot(vk::CommandPoolCreateFlagBits::eTransient));
			found = m_slots.size() - 1;
		} else {
			// All slots are in-flight and at cap: wait for the oldest submitted slot so we
			// never leak pools or deadlock (every slot's last_tick <= submitted_tick).
			size_t   oldest_idx  = 0;
			uint64_t oldest_tick = UINT64_MAX;
			for (size_t i = 0; i < m_slots.size(); ++i) {
				if (m_slots[i].last_tick < oldest_tick) {
					oldest_tick = m_slots[i].last_tick;
					oldest_idx  = i;
				}
			}
			const PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::CommandPool);
			m_master.Wait(oldest_tick);
			found = oldest_idx;
		}
	}

	m_active_slot = *found;
	auto& next    = m_slots[m_active_slot];
	if (next.next > 0) {
		if (m_recorded) {
			CommandRecorder::ResetCommandPool(m_graphics.device, next.pool);
		} else {
			const auto reset_result =
			    m_graphics.device.resetCommandPool(next.pool, vk::CommandPoolResetFlags {});
			EXIT_NOT_IMPLEMENTED(reset_result != vk::Result::eSuccess);
		}
		next.next = 0;
	}
	next.last_tick = 0;
}

void CommandScheduler::CommandPool::MaybeAdvanceSlot(uint64_t submitted_tick) {
	if (m_use_slots && m_slots[m_active_slot].next >= MaxBuffersPerSlot) {
		AdvanceFrameSlot(submitted_tick);
	}
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit() {
	if (m_use_slots) {
		auto& slot = m_slots[m_active_slot];
		if (slot.next >= slot.buffers.size()) {
			GrowSlot(slot);
		}
		slot.last_tick = std::max(slot.last_tick, m_master.CurrentTick());
		return slot.buffers[slot.next++];
	}
	auto       gpu_tick = m_master.KnownGpuTick();
	const auto search   = [this, &gpu_tick](size_t begin, size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index]) {
				m_ticks[index] = m_master.CurrentTick();
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow();
		m_ticks[*found] = m_master.CurrentTick();
	}

	m_hint = (*found + 1) % m_ticks.size();
	return m_buffers[*found];
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics)
    : m_master(graphics), m_context(context), m_graphics(graphics),
      m_coalesce_submit(ReadSchedulerEnvFlag("KYTY_COALESCE_SUBMIT")),
      m_pool_reuse(!ReadSchedulerEnvFlagOff("KYTY_POOL_REUSE") &&
                   this == &context.GetCommandScheduler()),
      m_early_submit(!ReadSchedulerEnvFlagOff("KYTY_EARLY_SUBMIT") && !m_coalesce_submit),
      m_recorded(CommandRecorder::Enabled() && this == &context.GetCommandScheduler()),
      m_command_pool(graphics, m_master, graphics.queue_family, m_pool_reuse, m_recorded),
      m_command(*this), m_gpu_timer(*this),
      m_priority_thread([this](std::stop_token stop) { PriorityOperationsThread(stop); }),
      m_async_command(*this) {
	m_pending_buffers.reserve(8);
	m_submit_scratch.cmd_infos.reserve(8);
	m_submit_scratch.wait_infos.reserve(SubmitInfo::MaxSemaphores);
	m_submit_scratch.signal_infos.reserve(SubmitInfo::MaxSemaphores);
	m_retire_scratch.reserve(32);
}

CommandScheduler::~CommandScheduler() {
	Shutdown();
}

void CommandScheduler::Shutdown() {
	{
		std::unique_lock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			// A priority callback cannot join its own runner, while a normal callback can be
			// executing inside the shutdown owner's final PopPendingOperations. The owning
			// thread will finish shutdown after this callback returns.
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			m_operation_available.wait(
			    lock, [this] { return m_operation_state == OperationState::Closed; });
			return;
		}
		m_operation_state = OperationState::Draining;
	}
	if (!m_command.IsInvalid() || !m_pending_buffers.empty()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	StopAfterCompute();
	PopPendingOperations();
	DrainPriorityOperations();
	m_priority_thread.request_stop();
	m_operation_available.notify_all();
	if (m_priority_thread.joinable()) {
		m_priority_thread.join();
	}
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(!m_pending_operations.empty() || !m_priority_operations.empty() ||
		        m_priority_active_tick != 0);
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
}

void CommandScheduler::Begin(HW::Context& registers, HW::UserConfig& user_config,
                             HW::Shader& shaders) {
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	m_command.Bind(registers, user_config, shaders);

	if (m_command.IsInvalid()) {
		BeginNext();
	}
}

void CommandScheduler::Flush() {
	SubmitInfo submit;
	Flush(submit);
}

void CommandScheduler::Flush(SubmitInfo& submit) {
	Submit(submit);
	BeginNext();
}

void CommandScheduler::FlushFrame() {
	m_pass_change_submits = 0;
	const auto tick = Submit();
	m_command_pool.AdvanceFrameSlot(tick);
	if (m_async_pool != nullptr) {
		m_async_pool->AdvanceFrameSlot(tick);
	}
	BeginNext();
}

void CommandScheduler::QueueBuffer() {
	if (!m_coalesce_submit) {
		Flush();
		return;
	}
	EXIT_IF(m_command.IsInvalid());
	m_gpu_timer.EndBuffer();
	m_command.End();
	m_pending_buffers.push_back(m_command.m_buffer);
	m_command.m_buffer = nullptr;
	BeginNext();
}

bool CommandScheduler::HoldsWork() {
	// Without early submissions nobody counts the draws and dispatches of the tick.
	if (!m_early_submit || m_work_tick == CurrentTick() || m_command.m_touched || m_async_open ||
	    !m_pending_buffers.empty() || !m_first_barriers.empty() || !m_first_copies.empty()) {
		return true;
	}
	std::lock_guard lock(m_operation_mutex);
	const auto      waits = [&](const auto& operations) {
		return !operations.empty() && operations.back().tick == CurrentTick();
	};
	return waits(m_pending_operations) || waits(m_priority_operations);
}

void CommandScheduler::CountWork(uint32_t following, bool pass_change) {
	constexpr uint32_t WorkPerCheck = 16;
	// The next submission takes up the pass again. Every pass loads and stores its targets, so that
	// costs only time, for which more has to be recorded first.
	constexpr uint32_t WorkInPass = 32;
	// A draw outside of a pass begins one. With so many behind it even a little work before it goes ahead.
	constexpr uint32_t DrawsOfLongPass = 32;
	constexpr uint32_t WorkBeforePass  = 4;
	const bool in_passes = g_submit_in_pass == 1 || (g_submit_in_pass == 3 && m_trial_cuts);
	// Submits once the card works on the last submission, not only after it. KYTY_SUBMIT_AHEAD=0: only after.
	static const bool ahead = !ReadSchedulerEnvFlagOff("KYTY_SUBMIT_AHEAD");
	m_work_count++;
	if (PassProbe::s_active && PassProbe::TakesCut()) [[unlikely]] {
		Flush();
	}
	if (!m_early_submit) {
		if (WaitLog::g_enabled) [[unlikely]] {
			WaitLog::NoteItem();
		}
		return;
	}
	if (const auto tick = CurrentTick(); m_work_tick != tick) {
		m_work_tick  = tick;
		m_work       = 0;
		m_work_check = WorkPerCheck;
	}
	const bool in_pass        = m_command.OpenPass() != 0;
	// These take long one after the other and hardly longer together, see g_lds_slices.
	if (g_lds_slices == 1 && m_command.ComputePending() && m_command.HoldsLds()) {
		m_work++;
		if (WaitLog::g_enabled) [[unlikely]] {
			WaitLog::NoteItem();
		}
		return;
	}
	const bool between_passes = in_pass && pass_change && g_submit_between_passes &&
	                            m_pass_change_submits < s_max_pass_change_submits &&
	                            (m_work >= WorkPerCheck ||
	                             (following >= DrawsOfLongPass && m_work >= WorkBeforePass));
	const bool before_pass    = !in_pass && following >= DrawsOfLongPass && m_work >= WorkBeforePass;
	if (between_passes || before_pass ||
	    (m_work >= m_work_check && (!in_pass || (in_passes && m_work >= WorkInPass)))) {
		const auto before =
		    m_work_tick > 2 && (between_passes || before_pass || (ahead && m_work >= WorkInPass)) ? 2u : 1u;
		// While dispatches are recorded for the compute queue, that one counts too.
		if (m_async_open ? IsFree(m_work_tick - before) : IsGraphicsDone(m_work_tick - before)) {
			auto& stats = PerfDiag::GetStats();
			stats.idle_submits.fetch_add(1, std::memory_order_relaxed);
			stats.pass_submits.fetch_add(in_pass && !between_passes ? 1 : 0, std::memory_order_relaxed);
			if (between_passes) {
				m_pass_change_submits++;
				m_next_pass_change = true;
				stats.submits_between_passes.fetch_add(1, std::memory_order_relaxed);
			} else if (before_pass) {
				stats.submits_before_pass.fetch_add(1, std::memory_order_relaxed);
			} else if (before == 2u && !IsGraphicsDone(m_work_tick - 1u)) {
				stats.submits_ahead.fetch_add(1, std::memory_order_relaxed);
			}
			const auto draw_tick = DrawTick();
			const auto bda_tick  = BdaTick();
			const bool bda_known = m_command.m_bda_tick == bda_tick;
			const bool followed  = m_command.m_bda_followed;
			Flush();
			m_work_tick = CurrentTick();
			m_idle_from = bda_tick;
			m_idle_tick = m_work_tick;
			if (in_pass && !between_passes) {
				m_cut_from = draw_tick;
				m_cut_tick = m_work_tick;
			}
			// For PrepareComputeBda, which goes by BdaTick. The check mode looks again and counts what was left
			// waiting.
			if (bda_known && g_keep_bda_window != 2) [[likely]] {
				m_command.m_bda_followed = followed;
			}
			m_work = 0;
		}
		if (!between_passes) {
			m_work_check = m_work + WorkPerCheck;
		}
	}
	// After the submission above: this draw or dispatch goes into the next one.
	if (WaitLog::g_enabled) [[unlikely]] {
		WaitLog::NoteItem();
	}
	m_work++;
}

void CommandScheduler::EndTrialFrame() {
	if (g_whole_lists == 3) [[unlikely]] {
		static const bool allowed = Turns::Allowed("KYTY_WHOLE_LISTS");
		static Turns      turns;
		if (allowed) {
			g_keeps_lists_whole = turns.Next(std::chrono::duration_cast<std::chrono::seconds>(
			                                     std::chrono::steady_clock::now().time_since_epoch()).count());
		}
	}
	m_pass_change_submits = 0;
	m_hot_submits         = 0;
	m_gpu_timer.EndGuestFrame();
	if (g_submit_in_pass != 3) [[likely]] {
		return;
	}
	using Common::DebugCounters::Counter;
	const auto& stats = PerfDiag::GetStats();
	m_trial_cuts = m_trial.EndFrame(
	    SubmitTrial::Clock::now(),
	    {.card_busy_ms = m_gpu_timer.CardBusyMs(),
	     .bda_ms       = static_cast<double>(stats.bda_sync_ns.load(std::memory_order_relaxed)) / 1e6,
	     .write_faults = stats.write_faults.load(std::memory_order_relaxed),
	     .submits      = Common::DebugCounters::Get(Counter::QueueSubmits),
	     .paused_ns    = Common::GuestPause::PausedInAllNs()});
}

void CommandScheduler::SubmitRecorded() {
	constexpr uint32_t MinimumWork = 1;
	// Dispatches with their LDS in a buffer take long one after the other and hardly longer together, see
	// g_lds_slices. With a submission for each of them none overlaps another. What comes after them submits.
	const auto holds_lds = [](const CommandBuffer& command) { return command.ComputePending() && command.HoldsLds(); };
	if (g_lds_slices == 1 && (holds_lds(m_command) || (m_async_open && holds_lds(m_async_command)))) {
		return;
	}
	// So many in a frame go at once. In a fight of Ghost of Yotei the pages that the cloth solver
	// writes can become such ones, and then each of its some 400 dispatches a frame got a
	// submission of its own. Dispatches overlap within one only, so the card needed 60 ms for what
	// takes it 5, and everything waited for it.
	constexpr uint32_t AtOnce = 6;
	// Past them, or for all with KYTY_FEWER_HOT_SUBMITS=1: not while more than one submission is
	// ahead of it; CountWork submits it once the GPU gets there. With 0 all go at once. For all of
	// them it left 55 of 370 per frame in a heavy place, but the waits for the results got longer
	// and the frames no shorter.
	static const uint32_t at_once = [] {
		const char* value = std::getenv("KYTY_FEWER_HOT_SUBMITS");
		return value == nullptr || value[0] == '\0' ? AtOnce : value[0] == '0' ? UINT32_MAX : 0u;
	}();
	if (!m_early_submit || m_work_tick != CurrentTick() || m_work < MinimumWork) {
		return;
	}
	if (m_hot_submits >= at_once && m_work_tick >= 2 && !IsFree(m_work_tick - 2)) {
		return;
	}
	// The dispatches of such a list mostly follow each other on the card, so a piece of it is done hardly sooner,
	// and each costs a change of queue. CountWork still submits if the card runs dry, and so does who waits.
	if (RecordsCompute() && m_guest_queue == m_async_queue) {
		auto& stats = PerfDiag::GetStats();
		(g_keeps_lists_whole ? stats.list_submits_left : stats.list_submits).fetch_add(1, std::memory_order_relaxed);
		if (g_keeps_lists_whole) return;
	}
	m_hot_submits++;
	PerfDiag::GetStats().hot_submits.fetch_add(1, std::memory_order_relaxed);
	Flush();
}

void CommandScheduler::Finish() {
	CheckActive();
	if (!m_command.IsInvalid() || !m_pending_buffers.empty()) {
		Submit();
	}
	const auto wait_tick = CurrentTick() - 1;
	{
		PerfDiag::ScopedWaitReasonIfUnknown scope(PerfDiag::WaitReason::Finish);
		m_master.Wait(wait_tick);
	}
	m_command_pool.AdvanceFrameSlot(wait_tick);
	BeginNext();
	PopPendingOperations();
}

void CommandScheduler::Wait(uint64_t tick) {
	WaitTick(tick, false);
}

void CommandScheduler::WaitFinished(uint64_t tick) {
	WaitTick(tick, true);
}

void CommandScheduler::WaitTick(uint64_t tick, bool finished) {
	const auto wait = [&] { finished ? m_master.WaitFinished(tick) : m_master.Wait(tick); };
	EXIT_IF(tick > CurrentTick());
	if (tick == CurrentTick()) {
		CheckActive();
		// A stream-buffer wrap can wait while a draw is being prepared through a reference to
		// Current(). The wrapper stays stable while its pooled Vulkan buffer is retired. Deferred
		// resources are released only at the next GPU operation boundary.
		const auto submitted_tick = Submit();
		EXIT_IF(submitted_tick != tick);
		wait();
		BeginNext();
	} else {
		wait();
	}
}

void CommandScheduler::PopPendingOperations() {
	if (g_deferred_callback_scheduler == this) {
		return;
	}
	const CommandRecorder::FinishedWork finished(m_recorded);
	std::lock_guard                     retire_lock(m_retire_mutex);

	TakeOperations(m_master.KnownGpuTick());
	// The known tick can be old, so what is left may be finished too. Refresh outside
	// m_operation_mutex, so that QueueOperation and PriorityOperationsThread never wait for the driver.
	if (m_first_pending.load(std::memory_order_relaxed) != 0) {
		m_master.Refresh();
		TakeOperations(m_master.KnownGpuTick());
	}
	RunTakenOperations();
}

void CommandScheduler::PopBeforeWork() {
	constexpr uint32_t CallsPerRefresh = 16;
	const auto         first           = m_first_pending.load(std::memory_order_relaxed);
	if (first == 0 || first == CurrentTick()) {
		return;
	}
	if (!m_master.IsFree(first)) [[likely]] {
		if (++m_pop_calls % CallsPerRefresh != 0) [[likely]] {
			return;
		}
		m_master.Refresh();
	}
	auto tick = m_master.KnownGpuTick();
	{
		std::lock_guard lock(m_operation_mutex);
		const auto      priority = m_priority_active_tick != 0       ? m_priority_active_tick
		                           : !m_priority_operations.empty() ? m_priority_operations.front().tick
		                                                             : UINT64_MAX;
		tick                     = std::min(tick, priority - 1u);
	}
	if (tick < first || g_deferred_callback_scheduler == this) {
		return;
	}
	const CommandRecorder::FinishedWork finished(m_recorded);
	std::lock_guard                     retire_lock(m_retire_mutex);
	TakeOperations(tick);
	RunTakenOperations();
}

void CommandScheduler::TakeOperations(uint64_t tick) {
	std::lock_guard lock(m_operation_mutex);
	while (!m_pending_operations.empty() && m_pending_operations.front().tick <= tick) {
		m_retire_scratch.push_back(std::move(m_pending_operations.front()));
		m_pending_operations.pop();
	}
	m_first_pending.store(m_pending_operations.empty() ? 0 : m_pending_operations.front().tick,
	                      std::memory_order_relaxed);
}

void CommandScheduler::RunTakenOperations() {
	if (m_retire_scratch.empty()) {
		return;
	}
	WaitPriorityOperations(m_retire_scratch.back().tick); // Queued in the order of their ticks.
	for (auto& op: m_retire_scratch) {
		RunOperation(std::move(op.callback));
	}
	m_retire_scratch.clear();
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), false);
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), true);
}

void CommandScheduler::QueueOperation(Common::UniqueFunction<void>&& operation, bool priority) {
	CheckActive();
	EXIT_IF(!operation);
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		auto& queue = priority ? m_priority_operations : m_pending_operations;
		queue.push({std::move(operation), CurrentTick()});
		if (!priority && queue.size() == 1) {
			m_first_pending.store(queue.front().tick, std::memory_order_relaxed);
		}
		lock.unlock();
		if (priority) {
			m_operation_available.notify_one();
		}
		return;
	}
	if (g_deferred_callback_scheduler != this) {
		m_operation_available.wait(lock,
		                           [this] { return m_operation_state == OperationState::Closed; });
	}
	lock.unlock();
	operation();
}

bool CommandScheduler::HasPendingPriorityOperations() {
	std::lock_guard lock(m_operation_mutex);
	return !m_priority_operations.empty() || m_priority_active_tick != 0;
}

void CommandScheduler::PriorityOperationsThread(std::stop_token stop) {
	if (this == &m_context.GetCommandScheduler()) {
		Common::LongFrames::Watch(Common::LongFrames::Who::Completion);
	}
	const CommandRecorder::FinishedWork finished(m_recorded);
	while (!stop.stop_requested()) {
		PendingOperation operation;
		{
			std::unique_lock lock(m_operation_mutex);
			m_operation_available.wait(lock, [this, &stop] {
				return stop.stop_requested() || !m_priority_operations.empty();
			});
			if (stop.stop_requested()) {
				return;
			}
			operation = std::move(m_priority_operations.front());
			m_priority_operations.pop();
			m_priority_active_tick = operation.tick;
		}
		if (const auto delay = s_priority_delay_us.load(std::memory_order_relaxed); delay != 0) [[unlikely]] {
			std::this_thread::sleep_for(std::chrono::microseconds(delay));
		}
		{
			PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::PriorityThread);
			// Its signals do not depend on what earlier ticks still have on the compute queue.
			m_master.WaitFinished(operation.tick);
		}
		if (!stop.stop_requested()) {
			RunOperation(std::move(operation.callback));
		}
		{
			std::lock_guard lock(m_operation_mutex);
			m_priority_active_tick = 0;
		}
		m_operation_available.notify_all();
	}
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(
	    lock, [this] { return m_priority_operations.empty() && m_priority_active_tick == 0; });
}

void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	const auto done = [this, tick] {
		const bool active_before_or_at =
		    m_priority_active_tick != 0 && m_priority_active_tick <= tick;
		const bool queued_before_or_at =
		    !m_priority_operations.empty() && m_priority_operations.front().tick <= tick;
		return !active_before_or_at && !queued_before_or_at;
	};
	if (!done()) {
		const PerfDiag::GpuThreadScope scope(PerfDiag::GpuThreadTime::Wait);
		const Common::LongFrames::Scope waiting(PerfDiag::CardPart());
		m_operation_available.wait(lock, done);
	}
}

void CommandScheduler::RunOperation(Common::UniqueFunction<void>&& operation) {
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFree(tick);
}

bool CommandScheduler::IsFinished(uint64_t tick) {
	if (m_master.IsFinished(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFinished(tick);
}

bool CommandScheduler::IsGraphicsDone(uint64_t tick) {
	if (m_master.KnownGraphicsTick() >= tick) {
		return true;
	}
	m_master.Refresh();
	return m_master.KnownGraphicsTick() >= tick;
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
Kyty::GpuV2::GpuV2Adapter* CommandScheduler::V2() const noexcept {
	return this == &m_context.GetCommandScheduler() ? m_context.GetV2Adapter() : nullptr;
}
#endif

CommandBuffer& CommandScheduler::Current() {
	EXIT_IF(m_command.IsInvalid());
	if (m_follows && !m_hoists) [[unlikely]] {
		WaitForCompute(PerfDiag::AsyncWait::Queue);
	}
	// What is recorded here knows nothing of the placed buffers.
	if (m_foreign) [[unlikely]] {
		m_foreign = false;
		(void)m_command.SyncAll(PerfDiag::ComputeBarrier::Submit);
	}
	m_own = true;
	return m_command;
}

void CommandScheduler::PlaceBuffers(std::span<const ChunkBuffers::Buffer> buffers) {
	CheckActive();
	EXIT_IF(m_command.IsInvalid());
	if (buffers.empty()) {
		return;
	}
	// As any command of this guest queue, they follow its dispatches on the compute queue.
	if (m_follows) [[unlikely]] {
		WaitForCompute(PerfDiag::AsyncWait::Queue);
	}
	m_command.EndRendering();
	if (m_own) {
		m_own = false;
		(void)m_command.SyncAll(PerfDiag::ComputeBarrier::Submit);
	}
	// A buffer without commands stays open and goes behind these. The first of a submission may hold the
	// timer's start, which has to stay ahead of them.
	if (m_command.m_touched || (m_pending_buffers.empty() && m_gpu_timer.Timing())) {
		m_command.End();
		m_pending_buffers.push_back(std::exchange(m_command.m_buffer, nullptr));
		OpenBuffer(false);
	}
	for (const auto& buffer: buffers) {
		m_pending_buffers.push_back(buffer.command);
		m_placed.push_back(buffer);
	}
	m_foreign = true;
}

void CommandScheduler::RunInPass(std::span<const ChunkBuffers::Buffer> buffers) {
	CheckActive();
	EXIT_IF(m_command.OpenPass() == 0 || m_command.m_pieces == CommandBuffer::Pieces::None);
	if (buffers.empty()) {
		return;
	}
	m_run_scratch.clear();
	for (const auto& buffer: buffers) {
		m_run_scratch.push_back(buffer.command);
		m_in_passes.push_back(buffer);
	}
	if (m_command.m_pieces == CommandBuffer::Pieces::Primary) {
		// Until the pass is resumed Vulkan allows no command at all, so no barrier and no stamp of the timer, and
		// all its parts have to be in one submission. It is resumed at once for that: whoever submits, places
		// buffers or begins a section later ends it first (CommandBuffer::EndRendering).
		m_command.Handle().endRendering();
		m_command.m_rendering = false; // End() is not to end the pass, and Begin() expects none.
		m_command.End();
		m_pending_buffers.push_back(std::exchange(m_command.m_buffer, nullptr));
		m_pending_buffers.insert(m_pending_buffers.end(), m_run_scratch.begin(), m_run_scratch.end());
		OpenBuffer(false); // Knows that nothing is bound or set.
		CommandBuffer::BeginPass(m_command.Handle(), m_command.PassState(),
		                         vk::RenderingFlagBits::eResuming | vk::RenderingFlagBits::eSuspending);
		m_command.m_rendering = true;
		return;
	}
	m_command.Handle().executeCommands(static_cast<uint32_t>(m_run_scratch.size()), m_run_scratch.data());
	// All else that draws need they bind each time.
	m_dynamic_state.Invalidate();
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	if (auto* v2 = V2()) {
		v2->InvalidatePushState(static_cast<VkCommandBuffer>(m_command.m_buffer), false);
	}
#endif
}

CommandBuffer& CommandScheduler::Buffer() {
	EXIT_IF(m_command.IsInvalid());
	return m_command;
}

void CommandScheduler::BeginList(uint32_t guest_queue) {
	if ((guest_queue != 0) != (m_guest_queue != 0)) {
		m_gpu_timer.BeginGuestList(guest_queue != 0);
	}
	m_guest_queue = guest_queue;
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::Queue(guest_queue);
	}
	m_follows     = m_async_tick != 0 && guest_queue == m_async_queue;
}

bool CommandScheduler::UsesComputeQueue() const noexcept {
	return m_graphics.async_compute && !m_coalesce_submit;
}

CommandBuffer& CommandScheduler::OpenCompute() {
	if (m_async_open) [[likely]] {
		return m_async_command;
	}
	EXIT_IF(!UsesComputeQueue());
	if (m_async_tick != 0 && m_async_queue != m_guest_queue) {
		// Only one guest queue's order is kept.
		WaitForCompute(PerfDiag::AsyncWait::Queue);
	}
	if (RecordedGraphics()) {
		// Earlier work goes to the card now. The tick then holds only what these dispatches need.
		Flush();
	}
	if (m_async_pool == nullptr) {
		m_async_pool = std::make_unique<CommandPool>(
		    m_graphics, m_master, m_graphics.compute_queue_family, m_pool_reuse, m_recorded);
	}
	m_async_command.m_buffer = m_async_pool->Commit();
	if (m_recorded) {
		CommandRecorder::RouteBeside(m_async_command.m_buffer);
	}
	m_async_command.Begin();
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	if (auto* v2 = V2()) {
		v2->OnCommandBufferBegin(static_cast<VkCommandBuffer>(m_async_command.m_buffer));
	}
#endif
	m_gpu_timer.BeginAsync(m_async_command.m_buffer);
	m_async_command.m_touched = false;
	m_async_queue             = m_guest_queue;
	m_async_open              = true;
	m_follows                 = true;
	return m_async_command;
}

void CommandScheduler::WaitForCompute(PerfDiag::AsyncWait cause) {
	if (RecordsCompute()) {
		Flush();
	}
	if (m_async_tick != 0) {
		if (!IsFinished(m_async_tick)) {
			PerfDiag::GetStats().async_waits[static_cast<size_t>(cause)].fetch_add(
			    1, std::memory_order_relaxed);
			if (RecordedGraphics()) {
				Flush(); // What is recorded already does not have to wait.
			}
		}
		// Also if they are done: the wait makes what they wrote visible to the graphics queue.
		m_graphics_wait = std::exchange(m_async_tick, 0);
	}
	m_follows = m_async_open;
}

bool CommandScheduler::ComputeBehind() {
	if (!m_graphics.async_compute || m_guest_queue != m_async_queue) [[likely]] {
		return false;
	}
	return RecordsCompute() || HoldsSignals() || !IsFinished(m_async_last);
}

bool CommandScheduler::TakesCompute() {
	return UsesComputeQueue() && (m_guest_queue == m_async_queue ||
	                              (!RecordsCompute() && !HoldsSignals() && IsFinished(m_async_last)));
}

void CommandScheduler::AfterCompute(Common::UniqueFunction<void>&& store, uint64_t address,
                                    uint64_t size, Common::UniqueFunction<void>&& interrupt,
                                    std::optional<uint64_t> value) {
	m_held_stores.push_back({std::move(store), address, size, std::chrono::steady_clock::now(), value});
	const bool all_work = static_cast<bool>(interrupt);
	auto       run      = [this, until = m_stores_run + m_held_stores.size(),
	                       interrupt = std::move(interrupt)] {
		RunHeldStores(until);
		if (interrupt) {
			interrupt();
		}
		m_after_count.fetch_sub(1, std::memory_order_release);
	};
	m_after_count.fetch_add(1, std::memory_order_relaxed);
	QueueAfterCompute(std::move(run), all_work);
}

void CommandScheduler::RunHeldStores(uint64_t until) {
	while (m_stores_run < until) {
		const auto store = std::move(m_held_stores.front());
		m_held_stores.pop_front();
		m_stores_run++;
		store.run();
		const auto held  = std::chrono::steady_clock::now() - store.since;
		auto&      stats = PerfDiag::GetStats();
		stats.async_signals.fetch_add(1, std::memory_order_relaxed);
		stats.async_signal_ns.fetch_add(
		    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(held).count()),
		    std::memory_order_relaxed);
	}
}

bool CommandScheduler::HoldsStore(uint64_t address, uint64_t size) const {
	return std::ranges::any_of(m_held_stores, [&](const auto& store) {
		return address < store.address + store.size && store.address < address + size;
	});
}

std::optional<uint64_t> CommandScheduler::HeldValue(uint64_t address, uint64_t size) const {
	// All held stores are from that guest queue, see TakesCompute.
	if (m_guest_queue != m_async_queue) {
		return std::nullopt;
	}
	// They run in the order of the calls, so the last one stays.
	const HeldStore* found = nullptr;
	for (const auto& store: m_held_stores) {
		if (address < store.address + store.size && store.address < address + size) {
			found = &store;
		}
	}
	if (found == nullptr || !found->value || address < found->address ||
	    address + size > found->address + found->size) {
		return std::nullopt;
	}
	return *found->value >> (8u * (address - found->address));
}

void CommandScheduler::BarrierCompute() {
	// A submitted buffer of that queue ended with a barrier for what follows it, see Submit.
	if (RecordsCompute()) {
		(void)m_async_command.SyncAll(PerfDiag::ComputeBarrier::Command);
	}
}

size_t CommandScheduler::HeldLabels() const {
	return static_cast<size_t>(
	    std::ranges::count_if(m_held_stores, [](const auto& store) { return store.size != 0; }));
}

void CommandScheduler::ReleaseStores() {
	WaitForCompute(PerfDiag::AsyncWait::Queue);
	// The dispatches may not have reached the driver yet, which closes the pages they write.
	m_context.GetPageManager().FinishCloses();
	RunHeldStores(m_stores_run + m_held_stores.size());
}

void CommandScheduler::ResumeAfterCompute(Common::UniqueFunction<void>&& operation) {
	QueueAfterCompute(std::move(operation), false);
}

void CommandScheduler::QueueAfterCompute(Common::UniqueFunction<void>&& operation, bool all_work) {
	const auto compute = RecordsCompute() ? CurrentTick() : m_async_last;
	const auto tick    = all_work ? CurrentTick() : compute;
	if (!m_after_thread.joinable()) {
		m_after_thread = std::jthread([this](std::stop_token stop) { AfterComputeThread(stop); });
	}
	{
		std::lock_guard lock(m_after_mutex);
		m_after_compute.push({{std::move(operation), tick}, compute});
	}
	m_after_available.notify_one();
}

void CommandScheduler::StopAfterCompute() {
	if (m_after_thread.joinable()) {
		m_after_thread.request_stop();
		m_after_thread.join();
	}
	m_after_count.store(0, std::memory_order_relaxed);
}

void CommandScheduler::AfterComputeThread(std::stop_token stop) {
	for (;;) {
		AfterOperation next;
		{
			std::unique_lock lock(m_after_mutex);
			// Once stopped, what is left still runs: all ticks are done then.
			if (!m_after_available.wait(lock, stop, [this] { return !m_after_compute.empty(); })) {
				return;
			}
			next = std::move(m_after_compute.front());
			m_after_compute.pop();
		}
		// A later tick can be done before the dispatches.
		m_master.WaitFinished(next.compute_tick);
		m_master.WaitFinished(next.tick);
		m_context.SendToGpu(std::move(next.callback));
	}
}

CommandBuffer& CommandScheduler::BeginCommand() {
	EXIT_IF(!m_command.IsInvalid());
	OpenBuffer(true);
	return m_command;
}

void CommandScheduler::OpenBuffer(bool times) {
	m_command.m_buffer = m_command_pool.Commit();
	if (m_recorded) {
		CommandRecorder::Route(m_command.m_buffer);
	}
	m_command.Begin();
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	if (auto* v2 = V2()) {
		v2->OnCommandBufferBegin(static_cast<VkCommandBuffer>(m_command.m_buffer));
	}
#endif
	m_dynamic_state.Invalidate();
	if (times) {
		m_gpu_timer.BeginBuffer();
	}
	m_command.m_touched = false;
}

uint64_t CommandScheduler::Submit(SubmitInfo submit) {
	const CommandTimes::Scope timed(CommandTimes::Part::Submit);
	const bool async = RecordsCompute();
	if (m_async_open) [[unlikely]] {
		// One without a dispatch is dropped.
		m_gpu_timer.EndAsync(m_async_command.Handle(PerfDiag::ComputeBarrier::Submit),
		                     async ? CurrentTick() : 0);
		m_async_command.End();
		m_async_open = false;
	}
	if (const auto done = m_master.KnownComputeTick(); done > m_async_waited) [[unlikely]] {
		// This wait is over already. It makes what the dispatches wrote visible to this queue, also if
		// later ones still run.
		m_graphics_wait = std::max(m_graphics_wait, done);
		m_async_tick    = done >= m_async_tick ? 0 : m_async_tick;
	}
	m_async_waited = std::max(m_async_waited, m_graphics_wait);
	if (m_graphics_wait != 0) [[unlikely]] {
		submit.AddWait(m_master.ComputeHandle(), m_graphics_wait);
	}
	if (const auto bind = m_graphics.texture_binds.load(std::memory_order_acquire); bind > m_bind_waited) {
		// Holds for all later work of this queue, and through its tick for the compute queue.
		submit.AddWait(m_graphics.texture_bind_semaphore, bind);
		m_bind_waited = bind;
	}
	if (m_early_results != nullptr && m_early_results->Started() != m_early_waited) [[unlikely]] {
		// They read what later commands of this queue may write, move or free. Mostly they are done long since.
		m_early_waited = m_early_results->Started();
		submit.AddWait(m_early_results->Timeline(), m_early_waited);
	}
	const bool pass_change = std::exchange(m_next_pass_change, false);
	if (!m_command.IsInvalid()) {
		if (m_command.OpenPass() != 0) {
			// The next submission can take up the pass with its targets in the same state, which gives no
			// barrier, and submissions alone do not order their attachments' loads after the stores here.
			m_command.EndRendering();
			(void)m_command.SyncAll(PerfDiag::ComputeBarrier::Submit);
		}
		if (BurnProbe::CardEnabled()) [[unlikely]] {
			BurnCard();
		}
		m_gpu_timer.EndBuffer(m_graphics_wait != 0 && !m_master.IsFinished(m_graphics_wait), pass_change);
		m_command.End();
		m_pending_buffers.push_back(m_command.m_buffer);
		m_command.m_buffer = nullptr;
	}
	PlaceFirst();
	m_section_at = 0;
	m_sections.fetch_add(1); // Before anything of the next submission is recorded.
	EXIT_IF(m_pending_buffers.empty() && submit.num_wait_semaphores == 0 &&
	        submit.num_signal_semaphores == 0);
	EXIT_IF(m_graphics.queue == nullptr);

	// Only one thread at a time submits a scheduler's work, so ticks follow the order of submission.
	if (async) [[unlikely]] {
		m_master.NoteCompute(CurrentTick());
	}
	const auto tick = m_master.NextTick();
	if (WaitLog::g_enabled) [[unlikely]] {
		if (this == &m_context.GetCommandScheduler()) {
			WaitLog::NoteSubmit(tick, m_master);
		}
	}
	submit.AddSignal(m_master.Handle(), tick);
	if (ChunkTrace::g_enabled) [[unlikely]] {
		ChunkTrace::Submit(tick, PerfDiag::WaitReasonName(PerfDiag::CurrentWaitReason()),
		                   PerfDiag::g_cp_opcode);
	}
	m_graphics_wait          = 0;
	const auto transfer      = m_upload_queue != nullptr ? m_upload_queue->Started() : 0;
	const bool reads         = std::exchange(m_upload_waited, transfer) != transfer;
	auto&              pages = m_context.GetPageManager();
	Common::FrameLatency::Tag latency;
	if (Common::FrameLatency::Active() && this == &m_context.GetCommandScheduler()) [[unlikely]] {
		latency = Common::FrameLatency::NextSubmission();
	}
	const QueuedSubmit work {&m_graphics,
	                         &m_submit_scratch,
	                         submit,
	                         tick,
	                         &pages,
	                         pages.Closes(),
	                         false,
	                         m_upload_jobs,
	                         m_upload_jobs != nullptr ? m_upload_jobs->Requested() : 0u,
	                         m_recorded,
	                         reads ? m_upload_queue : nullptr,
	                         transfer,
	                         {latency.frame, latency.first, latency.last && !async}};
	if (m_recorded) {
		CommandRecorder::EnqueueSubmit(&QueueSubmit2, &work, sizeof(work), m_pending_buffers);
	} else {
		// A presented frame was drawn by the submissions before it.
		if (submit.after_recorded) {
			CommandRecorder::SyncQueue();
		}
		QueueSubmit2(&work, m_pending_buffers.data(),
		             static_cast<uint32_t>(m_pending_buffers.size()));
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);
	if (async) [[unlikely]] {
		SubmitInfo after;
		after.AddWait(m_master.Handle(), tick);
		after.AddSignal(m_master.ComputeHandle(), tick);
		QueuedSubmit beside {
		    &m_graphics, &m_submit_scratch, after, tick, &pages, pages.Closes(), true};
		beside.latency = {latency.frame, false, latency.last};
		if (m_recorded) {
			CommandRecorder::EnqueueSubmit(&QueueSubmit2, &beside, sizeof(beside),
			                               {&m_async_command.m_buffer, 1});
		} else {
			QueueSubmit2(&beside, &m_async_command.m_buffer, 1);
		}
		PerfDiag::GetStats().async_submits.fetch_add(1, std::memory_order_relaxed);
		m_async_tick = m_async_last = tick;
	}
	m_async_command.m_buffer = nullptr;
	m_follows                = m_async_tick != 0 && m_guest_queue == m_async_queue;

	m_pending_buffers.clear();
	// Their pools wait for this tick.
	for (const auto& buffer: m_placed) {
		ChunkBuffers::Release(buffer, tick);
	}
	m_placed.clear();
	for (const auto& buffer: m_in_passes) {
		ChunkBuffers::Release(buffer, tick);
	}
	m_in_passes.clear();
	m_command_pool.MaybeAdvanceSlot(tick);
	if (async) {
		m_async_pool->MaybeAdvanceSlot(tick);
	}
	return tick;
}

void CommandScheduler::BurnCard() {
	if (!GuestGpu::IsGpuThread() || this != &m_context.GetCommandScheduler()) {
		return;
	}
	bool       shader  = false;
	const auto part_ns = BurnProbe::CardPartNs(shader);
	if (m_card_burn == nullptr) {
		if (part_ns == 0) {
			return;
		}
		m_card_burn = std::make_unique<CardBurn>(*this);
	}
	// Without a part it only reads the times of earlier ones. What it binds needs no restoring: the
	// buffer ends here, and the next one begins with nothing bound.
	m_card_burn->Record(part_ns != 0 ? m_command.Handle(PerfDiag::ComputeBarrier::Submit) : vk::CommandBuffer {},
	                    CurrentTick(), part_ns, shader);
}

void CommandScheduler::CopyFirst(vk::Buffer source, vk::Buffer destination,
                                 std::span<const vk::BufferCopy> regions, bool ordered, bool for_host) {
	if (regions.empty()) {
		return;
	}
	m_first_for_host = m_first_for_host || for_host;
	m_first_copies.push_back({source, destination, static_cast<uint32_t>(m_first_regions.size()),
	                          static_cast<uint32_t>(regions.size()), ordered});
	m_first_regions.insert(m_first_regions.end(), regions.begin(), regions.end());
	m_command.m_touched = true;
}

void CommandScheduler::BeginSection() {
	CheckActive();
	EXIT_IF(m_command.IsInvalid());
	m_command.EndRendering();
	(void)m_command.SyncAll(PerfDiag::ComputeBarrier::Upload);
	GpuTimer::Note(GpuTimer::BufferCopy);
	m_command.End();
	m_pending_buffers.push_back(std::exchange(m_command.m_buffer, nullptr));
	PlaceFirst();
	m_section_at = m_pending_buffers.size();
	m_sections.fetch_add(1);
	m_signal_tick        = 0;
	m_address_write_tick = 0; // What such a shader stored is before the section.
	OpenBuffer(false);
	// Only the copies come between, and the barrier after them is for everything.
	m_command.m_synced = true;
}

void CommandScheduler::PlaceFirst() {
	if (const auto first = RecordFirst(); first) {
		m_pending_buffers.insert(m_pending_buffers.begin() + static_cast<ptrdiff_t>(m_section_at), first);
	}
}

vk::CommandBuffer CommandScheduler::RecordFirst() {
	if (m_first_barriers.empty() && m_first_copies.empty()) [[likely]] {
		return nullptr;
	}
	const auto buffer = m_command_pool.Commit();
	// The recorder's thread records the main buffer, of the same pool. It gets this one after that.
	if (m_recorded) {
		CommandRecorder::Route(buffer);
	}
	const vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	RequireVulkanSuccess(buffer.begin(&begin), "begin first commands");
	if (!m_first_barriers.empty()) {
		vk::DependencyInfo dependency {};
		dependency.imageMemoryBarrierCount = static_cast<uint32_t>(m_first_barriers.size());
		dependency.pImageMemoryBarriers    = m_first_barriers.data();
		buffer.pipelineBarrier2(dependency);
	}
	if (!m_first_copies.empty()) {
		constexpr auto any  = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		constexpr auto copy = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
		const auto     order = [&](vk::PipelineStageFlags from, vk::AccessFlags written,
		                           vk::PipelineStageFlags to, vk::AccessFlags used) {
			const vk::MemoryBarrier barrier {.srcAccessMask = written, .dstAccessMask = used};
			buffer.pipelineBarrier(from, to, {}, 1, &barrier, 0, nullptr, 0, nullptr);
		};
		// Any stage of earlier submissions may have used these buffers, and any of this one may next. Reads
		// before a copy only need the order, so just writes are made available. BeginSection has done it.
		if (!InLaterSection()) {
			order(vk::PipelineStageFlagBits::eAllCommands, vk::AccessFlagBits::eMemoryWrite,
			      vk::PipelineStageFlagBits::eTransfer, copy);
		}
		for (size_t i = 0; i < m_first_copies.size(); ++i) {
			const auto& entry = m_first_copies[i];
			if (entry.ordered && i != 0) [[unlikely]] {
				order(vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite,
				      vk::PipelineStageFlagBits::eTransfer, copy);
			}
			buffer.copyBuffer(entry.source, entry.destination, entry.count,
			                  m_first_regions.data() + entry.first);
		}
		vk::PipelineStageFlags next = vk::PipelineStageFlagBits::eAllCommands;
		if (std::exchange(m_first_for_host, false)) [[unlikely]] {
			next |= vk::PipelineStageFlagBits::eHost;
		}
		order(vk::PipelineStageFlagBits::eTransfer, vk::AccessFlagBits::eTransferWrite, next, any);
	}
	RequireVulkanSuccess(buffer.end(), "end first commands");
	m_first_barriers.clear();
	m_first_copies.clear();
	m_first_regions.clear();
	return buffer;
}

void CommandScheduler::BeginNext() {
	CheckActive();
	BeginCommand();
}

} // namespace Libs::Graphics
