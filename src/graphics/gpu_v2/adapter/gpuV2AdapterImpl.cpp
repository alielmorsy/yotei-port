#include "graphics/gpu_v2/adapter/gpuV2AdapterImpl.h"

#include <fmt/format.h>

#include <algorithm>
#include <span>

namespace Kyty::GpuV2 {

namespace {

// A mirror has one mapping of each address at a time: an unmap drops what was known there.
constexpr uint64_t MappingGen = 1;

// Of command buffers with push state. A host reuses its command buffers, so this is not met in practice.
constexpr size_t MaxPushTrackers = 512;

} // namespace

GpuV2Adapter::GpuV2Adapter(): m_impl(std::make_unique<Impl>()) {}

GpuV2Adapter::~GpuV2Adapter() {
	Shutdown();
}

bool GpuV2Adapter::Impl::Initialize(const ExternalVkDevice& ext, const GpuV2Config& config, std::string* err) {
	if (ready) {
		if (err != nullptr) {
			*err = "the V2 adapter is already initialized";
		}
		return false;
	}
	cfg = config;
	if (!vk.InitializeFromExternal(ext, cfg, err)) {
		return false;
	}
	if (!timeline.Initialize(vk, cfg, err)) {
		vk.Shutdown();
		return false;
	}
	cpu.Initialize(cfg);
	readback.Configure(cfg);
	has_gpu_writes = false;
	ready = true;
	return true;
}

void GpuV2Adapter::Shutdown() {
	if (!m_impl->ready) {
		return;
	}
	m_impl->ready             = false;
	m_spans                   = false;
	m_impl->collected_gfx     = 0;
	m_impl->collected_compute = 0;
	m_impl->timeline.Shutdown();
	m_impl->vk.Shutdown();
	std::scoped_lock lock(m_impl->push_mutex);
	m_impl->push.clear();
	m_impl->push_dropped = {};
}

bool GpuV2Adapter::IsReady() const noexcept {
	return m_impl->ready;
}

const GpuV2Config& GpuV2Adapter::Config() const noexcept {
	return m_impl->cfg;
}

void GpuV2Adapter::LogStartupBanner(std::FILE* out) const {
	if (!IsReady()) {
		return;
	}
	const auto& cfg  = m_impl->cfg;
	const char* push = cfg.push_descriptor_mode == PushDescriptorMode::Off           ? "off"
	                   : cfg.push_descriptor_mode == PushDescriptorMode::Incremental ? "incremental"
	                                                                                 : "verify";
	fmt::print(out,
	           "GPU: backend V2 active ({}; asyncCompute={} ({} compute queue) pushDescriptorMode={} deviceBlockMb={} "
	           "strictBudgetGc={} vramBudgetMb={} memoryPriority={} texturePriority={} "
	           "cpuSampleStride={} vmem: lateCloses={} protectMaxGapPages={} loadInPlace={} storeInPlace={} "
	           "fastWrites={})\n",
	           m_impl->vk.DeviceName(), cfg.async_compute, m_impl->vk.HasDedicatedCompute() ? "separate" : "no separate",
	           push, cfg.device_block_mb, cfg.strict_budget_gc, cfg.vram_budget_mb, cfg.enable_memory_priority,
	           cfg.texture_priority, cfg.cpu_sample_stride, cfg.vmem_late_closes,
	           cfg.vmem_protect_max_gap_pages, cfg.vmem_load_in_place, cfg.vmem_store_in_place, cfg.vmem_fast_writes);
}

void GpuV2Adapter::BeginFrame(uint64_t frame_index) {
	if (IsReady()) {
		m_impl->timeline.BeginFrame(frame_index);
		m_impl->cpu.BeginFrame(frame_index);
	}
}

void GpuV2Adapter::BeginCommandBuffer(QueueKind queue, VkCommandBuffer cmd) {
	if (IsReady()) {
		m_impl->timeline.BeginCommandBuffer(queue, cmd);
	}
}

uint32_t GpuV2Adapter::BeginSpan(QueueKind queue, VkCommandBuffer cmd, uint64_t pass_id, uint64_t shader_hash,
                                 const char* label) {
	return IsReady() ? m_impl->timeline.BeginGroup(queue, cmd, pass_id, shader_hash, label)
	                 : GpuTimelineProfiler::NoSpan;
}

void GpuV2Adapter::EndSpan(QueueKind queue, VkCommandBuffer cmd, uint32_t span_id) {
	if (IsReady()) {
		m_impl->timeline.EndSpan(queue, cmd, span_id);
	}
}

void GpuV2Adapter::EndCommandBuffer(QueueKind queue, VkCommandBuffer cmd) {
	if (IsReady()) {
		m_impl->timeline.EndCommandBuffer(queue, cmd, 0);
	}
}

void GpuV2Adapter::SetSubmittedTick(QueueKind queue, VkCommandBuffer cmd, uint64_t tick) {
	if (IsReady()) {
		m_impl->timeline.SetSubmittedTick(queue, cmd, tick);
	}
}

void GpuV2Adapter::CollectTimeline(uint64_t completed_gfx_tick, uint64_t completed_compute_tick) {
	if (!IsReady()) {
		return;
	}
	// Called before every piece of work of the host: nothing new finished, nothing to do.
	const bool gfx     = m_impl->collected_gfx.exchange(completed_gfx_tick) != completed_gfx_tick;
	const bool compute = m_impl->collected_compute.exchange(completed_compute_tick) != completed_compute_tick;
	if (!gfx && !compute) {
		return;
	}
	m_impl->timeline.CollectCompleted(completed_gfx_tick, completed_compute_tick);
	OnGpuComplete(QueueKind::Graphics, completed_gfx_tick);
	OnGpuComplete(QueueKind::AsyncCompute, completed_compute_tick);
}

void GpuV2Adapter::PrintReport(std::FILE* out, uint64_t frames) {
	if (!IsReady()) {
		return;
	}
	if (m_impl->cfg.gpu_profile_groups) { // Not in the emulator, which has GpuTimer.
		const auto totals = m_impl->timeline.GetTotals();
		const auto per    = static_cast<double>(std::max<uint64_t>(
		    totals.frames_collected != 0 ? totals.frames_collected : frames, 1));
		fmt::print(out,
		           "GPU_V2_TIMELINE: frames={} gfx={:.3f} async={:.3f} overlap={:.3f} union={:.3f} idle={:.3f} ms/frame "
		           "droppedCommandBuffers={} droppedSpans={}\n",
		           totals.frames_collected, totals.graphics_busy_ms / per, totals.async_busy_ms / per,
		           totals.overlap_ms / per, totals.union_busy_ms / per, totals.idle_gap_ms / per,
		           totals.dropped_command_buffers, totals.dropped_spans);
		for (size_t i = 0; i < std::min<size_t>(totals.top_passes.size(), 8); i++) {
			const auto& pass = totals.top_passes[i];
			fmt::print(out, "GPU_V2_TIMELINE:   {} pass={:x} shader={:016x} count={} {:.3f} ms/frame avg={:.1f} us\n",
			           pass.queue == QueueKind::Graphics ? "gfx  " : "async", pass.pass_id, pass.shader_hash,
			           pass.invocations, pass.total_ms / per, pass.avg_us);
		}
	}

	constexpr const char* Stages[] {"CleanLookup",    "SlowLookupUpload", "BarrierTransition",
	                                "DescriptorPrep", "PayloadFill",      "SubmitRecord"};
	static_assert(std::size(Stages) == static_cast<size_t>(CpuStage::Count));
	const auto cpu = m_impl->cpu.GetSummary();
	for (size_t i = 0; i < std::size(Stages); i++) {
		const auto& stage = cpu.stages[i];
		fmt::print(out, "GPU_V2_CPU: {} samples={} avg={:.0f} ns max={:.0f} ns est={:.3f} ms/frame\n", Stages[i],
		           stage.samples, stage.avg_ns, stage.max_ns, stage.est_ms_per_frame);
	}
	if (cpu.handovers != 0) {
		fmt::print(out, "GPU_V2_CPU: handovers={} avg={:.1f} us max={:.1f} us\n", cpu.handovers, cpu.handover_avg_us,
		           cpu.handover_max_us);
	}

	PushStats push;
	{
		std::scoped_lock lock(m_impl->push_mutex);
		push = m_impl->push_dropped;
		for (const auto& [cmd, tracker]: m_impl->push) {
			push += tracker.Stats();
		}
	}
	fmt::print(out, "GPU_V2_PUSH: full={} incremental={} skipped={} mismatches={}\n", push.full_pushes,
	           push.incremental_pushes, push.skipped_bindings, push.verify_mismatches);

	const auto     readback = m_impl->readback.GetStats();
	const uint64_t maps = m_impl->maps.load(), unmaps = m_impl->unmaps.load();
	const uint64_t cpu_writes = m_impl->cpu_writes.load(), gpu_writes = m_impl->gpu_writes.load();
	if ((maps | unmaps | cpu_writes | gpu_writes | readback.ring_hits | readback.lazy_promotions |
	     readback.stale_rejections) != 0) {
		fmt::print(out,
		           "GPU_V2_COHERENCE: maps={} unmaps={} cpuWrites={} gpuWrites={} ringHits={} lazyPromotions={} "
		           "staleRejections={}\n",
		           maps, unmaps, cpu_writes, gpu_writes, readback.ring_hits, readback.lazy_promotions,
		           readback.stale_rejections);
	}
}

bool GpuV2Adapter::ShouldSampleCpu(uint64_t op_index) const noexcept {
	return IsReady() && m_impl->cpu.ShouldSample(op_index);
}

void GpuV2Adapter::RecordCpuStageNs(uint32_t stage_index, uint64_t ns) {
	if (IsReady() && stage_index < static_cast<uint32_t>(CpuStage::Count)) {
		m_impl->cpu.RecordStageNs(static_cast<CpuStage>(stage_index), ns);
	}
}

void GpuV2Adapter::RecordHandoverNs(uint64_t ns) {
	if (IsReady()) {
		m_impl->cpu.RecordHandoverNs(ns);
	}
}

void GpuV2Adapter::OnCommandBufferBegin(VkCommandBuffer cmd) {
	// Without the filter there is no state to keep: FilterPushWrites then hands back everything.
	if (!IsReady() || m_impl->cfg.push_descriptor_mode == PushDescriptorMode::Off) {
		return;
	}
	std::scoped_lock lock(m_impl->push_mutex);
	if (m_impl->push.size() >= MaxPushTrackers && !m_impl->push.contains(cmd)) {
		// Buffers that lose their state get full pushes until they are begun again.
		for (const auto& [old, tracker]: m_impl->push) {
			m_impl->push_dropped += tracker.Stats();
		}
		m_impl->push.clear();
	}
	m_impl->push.try_emplace(cmd, m_impl->cfg.push_descriptor_mode).first->second.BeginCommandBuffer();
}

void GpuV2Adapter::InvalidatePushState(VkCommandBuffer cmd, bool is_compute) {
	if (!IsReady() || m_impl->cfg.push_descriptor_mode == PushDescriptorMode::Off) {
		return;
	}
	std::scoped_lock lock(m_impl->push_mutex);
	if (const auto it = m_impl->push.find(cmd); it != m_impl->push.end()) {
		it->second.Invalidate(is_compute ? BindPoint::Compute : BindPoint::Graphics);
	}
}

bool GpuV2Adapter::FilterPushWrites(VkCommandBuffer cmd, bool is_compute, VkPipelineLayout layout,
                                    const VkWriteDescriptorSet* full_writes, uint32_t full_count,
                                    std::vector<VkWriteDescriptorSet>& out_writes) {
	const std::span<const VkWriteDescriptorSet> full(full_writes, full_count);
	if (!IsReady() || m_impl->cfg.push_descriptor_mode == PushDescriptorMode::Off) {
		out_writes.assign(full.begin(), full.end());
		return !out_writes.empty();
	}
	std::scoped_lock lock(m_impl->push_mutex);
	if (const auto it = m_impl->push.find(cmd); it != m_impl->push.end()) {
		it->second.PrepareWrites(is_compute ? BindPoint::Compute : BindPoint::Graphics, layout, full, out_writes);
		return !out_writes.empty();
	}
	out_writes.assign(full.begin(), full.end());
	return !out_writes.empty();
}

void GpuV2Adapter::OnMapMemory(uint64_t vaddr, uint64_t size) {
	if (IsReady() && m_impl->has_gpu_writes.load(std::memory_order_acquire)) {
		// Whatever was known there is of an older mapping.
		m_impl->coherence.HandleUnmap({vaddr, size});
		m_impl->readback.HandleUnmap({vaddr, size});
		m_impl->maps++;
	}
}

void GpuV2Adapter::OnUnmapMemory(uint64_t vaddr, uint64_t size) {
	if (IsReady() && m_impl->has_gpu_writes.load(std::memory_order_acquire)) {
		m_impl->coherence.HandleUnmap({vaddr, size});
		m_impl->readback.HandleUnmap({vaddr, size});
		m_impl->unmaps++;
	}
}

void GpuV2Adapter::OnCpuWrite(uint64_t vaddr, uint64_t size) {
	if (IsReady() && m_impl->has_gpu_writes.load(std::memory_order_acquire)) {
		m_impl->coherence.HandleCpuWrite({vaddr, size}, MappingGen);
		m_impl->readback.NotifyCpuStoreRange({vaddr, size}, MappingGen);
		m_impl->cpu_writes++;
	}
}

void GpuV2Adapter::OnGpuWrite(uint64_t vaddr, uint64_t size, QueueKind queue, uint64_t tick) {
	if (!IsReady()) {
		return;
	}
	if (!m_impl->has_gpu_writes.load(std::memory_order_relaxed)) {
		m_impl->has_gpu_writes.store(true, std::memory_order_release);
	}
	if (const auto seq = m_impl->coherence.RegisterPreparedWrite({vaddr, size}, MappingGen, 1); seq != 0) {
		m_impl->coherence.CommitWrite(seq);
		m_impl->coherence.MarkSubmitted(seq, queue, tick);
		m_impl->gpu_writes++;
	}
}

void GpuV2Adapter::OnGpuComplete(QueueKind queue, uint64_t completed_tick) {
	if (IsReady() && m_impl->has_gpu_writes.load(std::memory_order_acquire)) {
		m_impl->coherence.AdvanceCompleted(queue, completed_tick);
	}
}

bool GpuV2Adapter::IsPageSafeToExpose(uint64_t page_base, uint64_t page_size) const {
	return !IsReady() || m_impl->coherence.IsPageSafeToExpose(page_base, page_size, MappingGen);
}

} // namespace Kyty::GpuV2
