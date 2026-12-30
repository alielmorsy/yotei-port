#include "graphics/gpu_v2/telemetry/gpuTimeline.h"

#include <algorithm>
#include <numeric>

namespace Kyty::GpuV2 {

QueueSweep SweepQueues(const std::vector<TickInterval>& graphics, const std::vector<TickInterval>& async,
                       int64_t from, int64_t to) {
	struct Edge {
		int64_t at    = 0;
		size_t  queue = 0;
		int     step  = 0;
	};
	std::vector<Edge> edges;
	const auto        add = [&](const std::vector<TickInterval>& intervals, size_t queue) {
		for (const auto& interval: intervals) {
			const auto begin = std::max(interval.begin, from);
			const auto end   = std::min(interval.end, to);
			if (begin < end) {
				edges.push_back({begin, queue, 1});
				edges.push_back({end, queue, -1});
			}
		}
	};
	add(graphics, 0);
	add(async, 1);
	std::ranges::sort(edges, {}, &Edge::at);

	QueueSweep         sweep;
	std::array<int, 2> open {};
	int64_t            at      = from;
	const auto         advance = [&](int64_t next) {
		const auto length = next - at;
		sweep.graphics += open[0] != 0 ? length : 0;
		sweep.async += open[1] != 0 ? length : 0;
		sweep.overlap += open[0] != 0 && open[1] != 0 ? length : 0;
		(open[0] != 0 || open[1] != 0 ? sweep.busy : sweep.idle) += length;
		at = next;
	};
	for (const auto& edge: edges) {
		advance(edge.at);
		open[edge.queue] += edge.step;
	}
	advance(std::max(at, to));
	return sweep;
}

bool GpuTimelineProfiler::Initialize(VkDeviceContext& vk, const GpuV2Config& cfg, std::string* err) {
	if (m_vk != nullptr || vk.Device() == VK_NULL_HANDLE) {
		if (err != nullptr) {
			*err = m_vk != nullptr ? "the GPU timeline is already initialized"
			                       : "the GPU timeline needs an initialized device";
		}
		return false;
	}
	m_vk     = &vk;
	m_labels = cfg.gpu_debug_labels && vk.SupportsDebugUtils();
	m_ms     = vk.TimestampPeriodNs() / 1e6;
	if (!cfg.gpu_profile_groups) {
		return true;
	}
	uint32_t bits = 64;
	for (size_t i = 0; i < m_queues.size(); i++) {
		const uint32_t valid = vk.TimestampValidBits(static_cast<QueueKind>(i));
		if (valid == 0) {
			continue;
		}
		bits = std::min(bits, valid);
		const VkQueryPoolCreateInfo info {.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
		                                  .queryType  = VK_QUERY_TYPE_TIMESTAMP,
		                                  .queryCount = SlotCount * SlotQueries};
		if (vk.Fn().vkCreateQueryPool(vk.Device(), &info, nullptr, &m_queues[i].pool) != VK_SUCCESS) {
			m_queues[i].pool = VK_NULL_HANDLE;
			Shutdown();
			if (err != nullptr) {
				*err = "vkCreateQueryPool failed for the GPU timeline";
			}
			return false;
		}
	}
	m_mask  = UINT64_MAX >> (64 - bits);
	m_timed = true;
	return true;
}

void GpuTimelineProfiler::Shutdown() {
	if (m_vk == nullptr) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	for (auto& queue: m_queues) {
		m_vk->Fn().vkDestroyQueryPool(m_vk->Device(), queue.pool, nullptr);
		queue = {};
	}
	m_vk     = nullptr;
	m_labels = false;
	m_timed  = false;
	m_host_completed = {};
	m_frames.clear();
	m_passes.clear();
	m_first_frame      = 0;
	m_frame_count      = 0;
	m_has_ticks        = false;
	m_last_raw         = 0;
	m_last_tick        = 0;
	m_has_swept        = false;
	m_swept_to         = 0;
	m_swept            = {};
	m_dropped_commands = 0;
	m_dropped_spans    = 0;
}

GpuTimelineProfiler::Queue* GpuTimelineProfiler::TimedQueue(QueueKind queue) {
	const auto index = static_cast<size_t>(queue);
	return index < m_queues.size() && m_queues[index].pool != VK_NULL_HANDLE ? &m_queues[index] : nullptr;
}

GpuTimelineProfiler::Slot* GpuTimelineProfiler::FindSlot(Queue& queue, VkCommandBuffer cmd, SlotState state) {
	const auto found = std::ranges::find_if(
	    queue.slots, [&](const Slot& slot) { return slot.state == state && slot.cmd == cmd; });
	return found != queue.slots.end() ? &*found : nullptr;
}

void GpuTimelineProfiler::Release(Slot& slot) {
	slot.state = SlotState::Free;
	slot.cmd   = VK_NULL_HANDLE;
	slot.spans.clear();
	slot.group = NoSpan;
	if (slot.frame >= m_first_frame) {
		m_frames[slot.frame - m_first_frame].outstanding--;
	}
}

void GpuTimelineProfiler::BeginFrame(uint64_t /*frame_index*/) {
	if (!m_timed) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	m_frames.emplace_back();
	CountFrames();
}

// A frame counts once all of its command buffers are collected. The last one stays, as it can get more.
void GpuTimelineProfiler::CountFrames() {
	while (!m_frames.empty()) {
		auto&      frame = m_frames.front();
		const bool last  = m_frames.size() == 1;
		if (frame.outstanding != 0) {
			return;
		}
		if (!frame.counted && (frame.used || !last)) {
			frame.counted = true;
			m_frame_count++;
		}
		if (last) {
			return;
		}
		m_frames.pop_front();
		m_first_frame++;
	}
}

void GpuTimelineProfiler::BeginCommandBuffer(QueueKind queue, VkCommandBuffer cmd) {
	if (!m_timed) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	auto*            timed = TimedQueue(queue);
	if (timed == nullptr) {
		return;
	}
	// Begun before, but never submitted.
	for (const auto state: {SlotState::Recording, SlotState::Ended}) {
		if (auto* old = FindSlot(*timed, cmd, state); old != nullptr) {
			Release(*old);
		}
	}
	auto* slot = FindSlot(*timed, VK_NULL_HANDLE, SlotState::Free);
	if (slot == nullptr) {
		// What the host told last can be old.
		if (uint64_t gfx = 0, compute = 0; m_vk->QueryHostTicks(gfx, compute)) {
			m_host_completed = {std::max(m_host_completed[0], gfx), std::max(m_host_completed[1], compute)};
		}
		Collect();
		slot = FindSlot(*timed, VK_NULL_HANDLE, SlotState::Free);
	}
	if (slot == nullptr) {
		m_dropped_commands++;
		return;
	}
	if (m_frames.empty()) {
		m_frames.emplace_back();
	}
	m_frames.back().outstanding++;
	m_frames.back().used = true;
	slot->state          = SlotState::Recording;
	slot->cmd            = cmd;
	slot->tick           = 0;
	slot->frame          = m_first_frame + m_frames.size() - 1;
	const auto first     = FirstQuery(static_cast<uint32_t>(slot - timed->slots.data()));
	m_vk->Fn().vkCmdResetQueryPool(cmd, timed->pool, first, SlotQueries);
	m_vk->Fn().vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timed->pool, first);
}

void GpuTimelineProfiler::BeginLabel(VkCommandBuffer cmd, const char* label) {
	if (m_labels) {
		const VkDebugUtilsLabelEXT info {.sType      = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
		                                 .pLabelName = label != nullptr ? label : "span"};
		m_vk->Fn().vkCmdBeginDebugUtilsLabelEXT(cmd, &info);
	}
}

void GpuTimelineProfiler::CloseGroup(Queue& queue, Slot& slot) {
	if (slot.group != NoSpan) {
		m_vk->Fn().vkCmdWriteTimestamp(
		    slot.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queue.pool,
		    FirstQuery(static_cast<uint32_t>(&slot - queue.slots.data())) + 3 + slot.group * 2);
		slot.group = NoSpan;
	}
}

uint32_t GpuTimelineProfiler::BeginGroup(QueueKind queue, VkCommandBuffer cmd, uint64_t pass_id,
                                         uint64_t shader_hash, const char* label) {
	BeginLabel(cmd, label);
	if (!m_timed) {
		return NoSpan;
	}
	std::scoped_lock lock(m_mutex);
	auto*            timed = TimedQueue(queue);
	if (timed == nullptr) {
		return NoSpan;
	}
	auto* slot = FindSlot(*timed, cmd, SlotState::Recording);
	if (slot == nullptr) {
		m_dropped_spans++;
		return NoSpan;
	}
	if (slot->group != NoSpan && slot->spans[slot->group].pass_id == pass_id) {
		return NoSpan;
	}
	CloseGroup(*timed, *slot);
	if (slot->spans.size() == MaxSpans) {
		m_dropped_spans++;
		return NoSpan;
	}
	slot->group = static_cast<uint32_t>(slot->spans.size());
	slot->spans.push_back({pass_id, shader_hash});
	m_vk->Fn().vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timed->pool,
	                               FirstQuery(static_cast<uint32_t>(slot - timed->slots.data())) + 2 + slot->group * 2);
	return NoSpan;
}

uint32_t GpuTimelineProfiler::BeginSpan(QueueKind queue, VkCommandBuffer cmd, uint64_t pass_id,
                                        uint64_t shader_hash, const char* label) {
	BeginLabel(cmd, label);
	if (!m_timed) {
		return NoSpan;
	}
	std::scoped_lock lock(m_mutex);
	auto*            timed = TimedQueue(queue);
	if (timed == nullptr) {
		return NoSpan;
	}
	auto* slot = FindSlot(*timed, cmd, SlotState::Recording);
	if (slot == nullptr || slot->spans.size() == MaxSpans) {
		m_dropped_spans++;
		return NoSpan;
	}
	const auto id = static_cast<uint32_t>(slot->spans.size());
	slot->spans.push_back({pass_id, shader_hash});
	// At the bottom like the end, so that a span starts when the work before it is done and not when the
	// card reads its first command. The spans of a queue then add up without counting time twice.
	m_vk->Fn().vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timed->pool,
	                               FirstQuery(static_cast<uint32_t>(slot - timed->slots.data())) + 2 + id * 2);
	return id;
}

void GpuTimelineProfiler::EndSpan(QueueKind queue, VkCommandBuffer cmd, uint32_t span_id) {
	if (span_id != NoSpan && m_timed) {
		std::scoped_lock lock(m_mutex);
		auto*            timed = TimedQueue(queue);
		auto*            slot  = timed != nullptr ? FindSlot(*timed, cmd, SlotState::Recording) : nullptr;
		if (slot != nullptr && span_id < slot->spans.size()) {
			m_vk->Fn().vkCmdWriteTimestamp(
			    cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timed->pool,
			    FirstQuery(static_cast<uint32_t>(slot - timed->slots.data())) + 3 + span_id * 2);
		}
	}
	if (m_labels) {
		m_vk->Fn().vkCmdEndDebugUtilsLabelEXT(cmd);
	}
}

void GpuTimelineProfiler::EndCommandBuffer(QueueKind queue, VkCommandBuffer cmd, uint64_t submitted_tick) {
	if (!m_timed) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	auto*            timed = TimedQueue(queue);
	auto*            slot  = timed != nullptr ? FindSlot(*timed, cmd, SlotState::Recording) : nullptr;
	if (slot == nullptr) {
		return;
	}
	CloseGroup(*timed, *slot);
	m_vk->Fn().vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timed->pool,
	                               FirstQuery(static_cast<uint32_t>(slot - timed->slots.data())) + 1);
	slot->tick  = submitted_tick;
	slot->state = submitted_tick != 0 ? SlotState::Submitted : SlotState::Ended;
}

void GpuTimelineProfiler::SetSubmittedTick(QueueKind queue, VkCommandBuffer cmd, uint64_t tick) {
	if (!m_timed) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	auto*            timed = TimedQueue(queue);
	auto*            slot  = timed != nullptr ? FindSlot(*timed, cmd, SlotState::Ended) : nullptr;
	if (slot == nullptr) {
		return;
	}
	if (tick == 0) {
		m_dropped_commands++;
		Release(*slot);
		return;
	}
	slot->tick  = tick;
	slot->state = SlotState::Submitted;
}

void GpuTimelineProfiler::CollectCompleted() {
	if (!m_timed) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	Collect();
}

void GpuTimelineProfiler::CollectCompleted(uint64_t completed_gfx_tick, uint64_t completed_compute_tick) {
	if (!m_timed) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	m_host_completed = {completed_gfx_tick, completed_compute_tick};
	Collect();
}

void GpuTimelineProfiler::Collect() {
	if (m_vk == nullptr) {
		return;
	}
	for (size_t i = 0; i < m_queues.size(); i++) {
		auto&      queue = m_queues[i];
		const auto kind  = static_cast<QueueKind>(i);
		if (queue.pool == VK_NULL_HANDLE) {
			continue;
		}
		// Of one device only one of the two is ever set: the host submits, or the device does.
		const uint64_t completed = std::max(m_vk->CompletedTimeline(kind), m_host_completed[i]);
		for (uint32_t slot = 0; slot < SlotCount; slot++) {
			if (queue.slots[slot].state == SlotState::Submitted && queue.slots[slot].tick <= completed) {
				CollectSlot(kind, queue, slot);
			}
		}
	}
	CountFrames();
	Sweep();
}

// Counters with fewer than 64 bits start over, after a minute with 36 of them.
int64_t GpuTimelineProfiler::Extend(uint64_t raw) {
	raw &= m_mask;
	if (m_has_ticks) {
		const uint64_t forward = (raw - m_last_raw) & m_mask;
		m_last_tick += forward <= m_mask / 2 ? static_cast<int64_t>(forward)
		                                     : -static_cast<int64_t>((m_last_raw - raw) & m_mask);
	}
	m_has_ticks = true;
	m_last_raw  = raw;
	return m_last_tick;
}

void GpuTimelineProfiler::CollectSlot(QueueKind kind, Queue& queue, uint32_t index) {
	struct Result {
		uint64_t ticks     = 0;
		uint64_t available = 0;
	};
	auto&      slot  = queue.slots[index];
	const auto count = 2 + 2 * slot.spans.size();
	m_results.assign(count * 2, 0);
	// NOT_READY when a span was never ended: the others are there still.
	const auto result = m_vk->Fn().vkGetQueryPoolResults(
	    m_vk->Device(), queue.pool, FirstQuery(index), static_cast<uint32_t>(count),
	    m_results.size() * sizeof(uint64_t), m_results.data(), sizeof(Result),
	    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
	const bool readable = result == VK_SUCCESS || result == VK_NOT_READY;
	const auto read     = [&](size_t first, TickInterval& interval) {
		if (!readable || m_results[first * 2 + 1] == 0 || m_results[first * 2 + 3] == 0) {
			return false;
		}
		interval.begin = Extend(m_results[first * 2]);
		interval.end   = Extend(m_results[first * 2 + 2]);
		return interval.end >= interval.begin;
	};
	if (TickInterval whole; read(0, whole)) {
		queue.pending.push_back(whole);
		queue.last_begin = queue.collected ? std::max(queue.last_begin, whole.begin) : whole.begin;
		queue.collected  = true;
	} else {
		m_dropped_commands++;
	}
	for (size_t i = 0; i < slot.spans.size(); i++) {
		if (TickInterval span; read(2 + i * 2, span)) {
			auto& total = m_passes[{kind, slot.spans[i].pass_id, slot.spans[i].shader_hash}];
			total.count++;
			total.ticks += span.end - span.begin;
		} else {
			m_dropped_spans++;
		}
	}
	Release(slot);
}

// Adds what no later command buffer can change to m_swept, so that `pending` stays short. Those of a queue
// begin in order: one still out begins after the last one collected.
void GpuTimelineProfiler::Sweep() {
	int64_t first = INT64_MAX;
	int64_t until = INT64_MIN;
	for (const auto& queue: m_queues) {
		for (const auto& interval: queue.pending) {
			first = std::min(first, interval.begin);
			until = std::max(until, interval.end);
		}
	}
	if (first == INT64_MAX) {
		return;
	}
	for (const auto& queue: m_queues) {
		if (std::ranges::any_of(queue.slots, [](const Slot& slot) { return slot.state != SlotState::Free; })) {
			if (!queue.collected) {
				return;
			}
			until = std::min(until, queue.last_begin);
		}
	}
	if (!m_has_swept) {
		m_has_swept = true;
		m_swept_to  = first;
	}
	if (until <= m_swept_to) {
		return;
	}
	const auto sweep = SweepQueues(m_queues[0].pending, m_queues[1].pending, m_swept_to, until);
	m_swept.graphics += sweep.graphics;
	m_swept.async += sweep.async;
	m_swept.overlap += sweep.overlap;
	m_swept.busy += sweep.busy;
	m_swept.idle += sweep.idle;
	m_swept_to = until;
	for (auto& queue: m_queues) {
		std::erase_if(queue.pending, [&](const TickInterval& interval) { return interval.end <= until; });
	}
}

TimelineTotals GpuTimelineProfiler::GetTotals() const {
	std::scoped_lock lock(m_mutex);
	// The rest that Sweep left, as far as it is known.
	int64_t first = INT64_MAX;
	int64_t last  = INT64_MIN;
	for (const auto& queue: m_queues) {
		for (const auto& interval: queue.pending) {
			first = std::min(first, interval.begin);
			last  = std::max(last, interval.end);
		}
	}
	QueueSweep rest;
	if (const auto from = m_has_swept ? m_swept_to : first; first != INT64_MAX && last > from) {
		rest = SweepQueues(m_queues[0].pending, m_queues[1].pending, from, last);
	}
	const auto     ms = [this](int64_t ticks) { return static_cast<double>(ticks) * m_ms; };
	TimelineTotals totals {.graphics_busy_ms        = ms(m_swept.graphics + rest.graphics),
	                       .async_busy_ms           = ms(m_swept.async + rest.async),
	                       .overlap_ms              = ms(m_swept.overlap + rest.overlap),
	                       .union_busy_ms           = ms(m_swept.busy + rest.busy),
	                       .idle_gap_ms             = ms(m_swept.idle + rest.idle),
	                       .frames_collected        = m_frame_count,
	                       .dropped_command_buffers = m_dropped_commands,
	                       .dropped_spans           = m_dropped_spans,
	                       .top_passes              = {}};
	for (const auto& [key, total]: m_passes) {
		const auto& [queue, pass_id, shader_hash] = key;
		totals.top_passes.push_back({.pass_id     = pass_id,
		                             .shader_hash = shader_hash,
		                             .queue       = queue,
		                             .invocations = static_cast<uint32_t>(total.count),
		                             .total_ms    = ms(total.ticks),
		                             .avg_us = ms(total.ticks) * 1e3 / static_cast<double>(total.count)});
	}
	std::ranges::stable_sort(totals.top_passes, std::ranges::greater {}, &PassTimingSummary::total_ms);
	if (totals.top_passes.size() > TopPasses) {
		totals.top_passes.resize(TopPasses);
	}
	return totals;
}

void CpuStageSampler::Initialize(const GpuV2Config& cfg) {
	m_stride = cfg.cpu_sample_stride;
	// Near the golden section, so that frames in a row begin far from each other.
	m_step = std::max(1u, static_cast<uint32_t>(static_cast<double>(m_stride) * 0.618));
	while (m_stride != 0 && std::gcd(m_step, m_stride) != 1) {
		m_step++;
	}
	m_phase  = 0;
	m_frames = 0;
	for (auto& stage: m_stages) {
		stage.Clear();
	}
	m_handover.Clear();
}

void CpuStageSampler::BeginFrame(uint64_t frame_index) {
	m_frames.fetch_add(1, std::memory_order_relaxed);
	if (m_stride != 0) {
		m_phase.store(static_cast<uint32_t>(frame_index % m_stride * m_step % m_stride), std::memory_order_relaxed);
	}
}

void CpuStageSampler::Total::Add(uint64_t value) {
	count.fetch_add(1, std::memory_order_relaxed);
	ns.fetch_add(value, std::memory_order_relaxed);
	uint64_t old = max.load(std::memory_order_relaxed);
	while (old < value && !max.compare_exchange_weak(old, value, std::memory_order_relaxed)) {
	}
}

void CpuStageSampler::Total::Clear() {
	count = 0;
	ns    = 0;
	max   = 0;
}

void CpuStageSampler::RecordStageNs(CpuStage stage, uint64_t ns) {
	if (stage < CpuStage::Count) {
		m_stages[static_cast<size_t>(stage)].Add(ns);
	}
}

void CpuStageSampler::RecordHandoverNs(uint64_t ns) {
	m_handover.Add(ns);
}

CpuStageSummary CpuStageSampler::GetSummary() const {
	const auto      average = [](uint64_t ns, uint64_t count) {
		return count != 0 ? static_cast<double>(ns) / static_cast<double>(count) : 0.0;
	};
	CpuStageSummary summary;
	summary.frames = m_frames.load(std::memory_order_relaxed);
	for (size_t i = 0; i < m_stages.size(); i++) {
		const uint64_t ns       = m_stages[i].ns.load(std::memory_order_relaxed);
		auto&          stage    = summary.stages[i];
		stage.samples           = m_stages[i].count.load(std::memory_order_relaxed);
		stage.avg_ns            = average(ns, stage.samples);
		stage.max_ns            = static_cast<double>(m_stages[i].max.load(std::memory_order_relaxed));
		stage.est_ms_per_frame  = average(ns, summary.frames) * m_stride / 1e6;
	}
	summary.handovers       = m_handover.count.load(std::memory_order_relaxed);
	summary.handover_avg_us = average(m_handover.ns.load(std::memory_order_relaxed), summary.handovers) / 1e3;
	summary.handover_max_us = static_cast<double>(m_handover.max.load(std::memory_order_relaxed)) / 1e3;
	return summary;
}

} // namespace Kyty::GpuV2
