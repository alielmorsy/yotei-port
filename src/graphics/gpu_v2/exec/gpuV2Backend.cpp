#include "graphics/gpu_v2/exec/gpuV2Backend.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace Kyty::GpuV2 {

namespace {

constexpr uint64_t WARMUP_BYTES = 128ull << 20;
constexpr uint64_t WORD_BYTES   = 4;

uint64_t NowNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

bool Contains(const GuestRange& outer, const GuestRange& inner) {
	return inner.address >= outer.address &&
	       inner.address - outer.address <= outer.size &&
	       inner.size <= outer.size - (inner.address - outer.address);
}

uint64_t WaitedNs(const PipeStats& stats) {
	return stats.drain_ns + stats.space_wait_ns;
}

} // namespace

bool GpuV2Backend::Initialize(const GpuV2Config& config, IGuestMemory& memory, std::string* err) {
	std::scoped_lock lock {m_mutex};
	if (m_parts != nullptr) {
		if (err != nullptr) {
			*err = "initialized already";
		}
		return false;
	}
	m_config   = config;
	auto parts = std::make_unique<Parts>(config, memory);
	parts->sampler.Initialize(config);
	parts->readbacks.Configure(config);
	const uint64_t slab_bytes = uint64_t {std::clamp(config.device_block_mb, 4u, 64u)} << 20;
	// Every part frees what it has when it goes, in the right order.
	if (!parts->vk.Initialize(config, err) || !parts->slabs.Initialize(parts->vk, config, err) ||
	    !parts->slabs.WarmupSlabs(static_cast<uint32_t>(std::max<uint64_t>(2, WARMUP_BYTES / slab_bytes)),
	                              err) ||
	    !parts->timeline.Initialize(parts->vk, config, err) || !parts->executor.Initialize(config, err)) {
		return false;
	}
	parts->slabs.EndWarmup();
	m_parts = std::move(parts);
	if (!m_parts->pipe.Start(
	        [this](const PacketHeader* header, const void* payload) { Consume(*header, payload); })) {
		m_parts.reset();
		if (err != nullptr) {
			*err = "cannot start the command pipe";
		}
		return false;
	}
	return true;
}

void GpuV2Backend::Shutdown() {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr) {
		return;
	}
	m_parts->pipe.Stop();
	m_parts->executor.Flush();
	m_parts->vk.WaitIdle();
	m_parts.reset();
	m_owned.Clear();
	m_next_op    = 1;
	m_frames     = 0;
	m_draws      = 0;
	m_dispatches = 0;
	m_in_frame   = false;
	m_stage_a_ns = 0;
	m_demand_reads   = 0;
	m_waited_reads   = 0;
	m_read_wait_us   = 0.0;
	m_first_frame_ns = 0;
}

// Stage B.
void GpuV2Backend::Consume(const PacketHeader& header, const void* payload) {
	auto& executor = m_parts->executor;
	auto& sampler  = m_parts->sampler;
	// The payload is aligned for all of these, and stays until this returns.
	const auto handover = [&](uint64_t op) {
		if (header.submit_time_ns != 0 && sampler.ShouldSample(op)) [[unlikely]] {
			sampler.RecordHandoverNs(NowNs() - header.submit_time_ns);
		}
	};
	switch (header.kind) {
		case PacketKind::Draw: {
			const auto& packet = *static_cast<const DrawPacket*>(payload);
			handover(packet.op);
			executor.Draw(packet);
			break;
		}
		case PacketKind::Dispatch: {
			const auto& packet = *static_cast<const DispatchPacket*>(payload);
			handover(packet.op);
			executor.Dispatch(packet);
			break;
		}
		case PacketKind::Upload: executor.Upload(*static_cast<const UploadPacket*>(payload)); break;
		case PacketKind::Custom: executor.WriteImage(*static_cast<const ImageWritePacket*>(payload)); break;
		case PacketKind::FrameBegin: executor.BeginFrame(*static_cast<const uint64_t*>(payload)); break;
		case PacketKind::FrameEnd: executor.EndFrame(); break;
		case PacketKind::Flush: executor.Flush(); break;
		case PacketKind::Barrier: break; // The executor finds the barriers itself.
	}
}

void GpuV2Backend::BeginFrame(uint64_t frame_index) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr) {
		return;
	}
	const uint64_t now = NowNs();
	if (m_first_frame_ns == 0) {
		m_first_frame_ns = now;
	}
	m_frame_begin_ns     = now;
	m_frame_begin_waited = WaitedNs(m_parts->pipe.GetStats());
	m_in_frame           = true;
	PublishCopies();
	(void)m_parts->pipe.Push(PacketKind::FrameBegin, &frame_index, sizeof(frame_index));
}

void GpuV2Backend::EndFrame() {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || !m_in_frame) {
		return;
	}
	(void)m_parts->pipe.Push(PacketKind::FrameEnd, nullptr, 0);
	m_in_frame             = false;
	m_last_frame_ns        = NowNs();
	const uint64_t wall    = m_last_frame_ns - m_frame_begin_ns;
	const uint64_t waited  = WaitedNs(m_parts->pipe.GetStats()) - m_frame_begin_waited;
	m_stage_a_ns += wall > waited ? wall - waited : 0;
	m_frames++;
}

bool GpuV2Backend::Usable(GuestRange range) const {
	return !range.Empty() && range.address != 0 && range.address % WORD_BYTES == 0 &&
	       m_parts->memory.IsMapped(range.address, range.size);
}

// An image that the GPU wrote is not in the buffer that covers its memory, so it takes the way over the guest.
bool GpuV2Backend::PrepareBuffers(const BufferBinding* buffers, uint32_t count) {
	for (uint32_t i = 0; i < count; ++i) {
		const GuestRange range {buffers[i].guest_address, buffers[i].size};
		if (!Usable(range)) {
			return false;
		}
		bool image = false;
		m_owned.ForEach(range,
		                [&](const GuestRange&, const Owner& owner) { image |= owner.kind != OwnerKind::Buffer; });
		if (image) [[unlikely]] {
			ReadbackResult ignored;
			if (!BringBack(range, m_parts->memory.MappingGeneration(range.address), ignored)) {
				return false;
			}
		}
	}
	return true;
}

uint64_t GpuV2Backend::CommitWrite(GuestRange range, uint64_t mapping_gen, Owner owner) {
	auto& tracker = m_parts->tracker;
	owner.seq     = tracker.RegisterPreparedWrite(range, mapping_gen, m_backing_gen);
	// Closed first: from the commit on, the guest must not see its old bytes.
	m_parts->guard.Set(range, PageGuard::Closed);
	tracker.CommitWrite(owner.seq);
	m_owned.Set(range, owner);
	return owner.seq;
}

bool GpuV2Backend::SubmitDraw(const DrawDesc& desc) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || desc.buffer_count > 1 || desc.image_count > MAX_IMAGE_BINDINGS) {
		return false;
	}
	if (desc.buffer_count != 0 && (desc.buffers[0].binding != 0 || desc.buffers[0].writable)) {
		return false;
	}
	const ImageBinding* target = nullptr;
	for (uint32_t i = 0; i < desc.image_count; ++i) {
		const auto& image = desc.images[i];
		if (image.writable) {
			if (target != nullptr) {
				return false;
			}
			target = &image;
		} else if (image.binding == 0 || image.binding > VkExecutor::DRAW_IMAGES) {
			return false;
		}
	}
	for (uint32_t i = 0; i < desc.image_count && target != nullptr; ++i) {
		if (!desc.images[i].writable && desc.images[i].image_id == target->image_id) {
			return false; // It would sample what it draws to.
		}
	}
	if (!PrepareBuffers(desc.buffers.data(), desc.buffer_count)) {
		return false;
	}
	const DrawPacket packet {desc, m_next_op++};
	m_draws++;
	return m_parts->pipe.Push(PacketKind::Draw, &packet, sizeof(packet));
}

bool GpuV2Backend::SubmitDispatch(const DispatchDesc& desc) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || desc.buffer_count == 0 || desc.buffer_count > 2 || desc.image_count > 1) {
		return false;
	}
	const BufferBinding* output = nullptr;
	uint32_t             seen   = 0;
	for (uint32_t i = 0; i < desc.buffer_count; ++i) {
		const auto& buffer = desc.buffers[i];
		if (buffer.binding > 1 || (seen & (1u << buffer.binding)) != 0 ||
		    buffer.writable != (buffer.binding == 0)) {
			return false;
		}
		seen |= 1u << buffer.binding;
		if (buffer.writable) {
			output = &buffer;
		}
	}
	if (output == nullptr || (desc.image_count != 0 && (desc.images[0].binding != VkExecutor::DISPATCH_IMAGE ||
	                                                    desc.images[0].writable))) {
		return false;
	}
	const GuestRange written {output->guest_address, output->size};
	if (desc.scalar_publish_addr != 0 &&
	    ((desc.scalar_publish_width != 4 && desc.scalar_publish_width != 8) ||
	     !Contains(written, {desc.scalar_publish_addr, desc.scalar_publish_width}))) {
		return false;
	}
	if (!PrepareBuffers(desc.buffers.data(), desc.buffer_count)) {
		return false;
	}
	DispatchPacket packet {desc, m_next_op++};
	packet.mapping_gen = m_parts->memory.MappingGeneration(written.address);
	packet.writer_seq  = CommitWrite(written, packet.mapping_gen,
	                                 {.kind   = OwnerKind::Buffer,
	                                  .scalar = desc.scalar_publish_addr != 0 && m_config.scalar_publish_ring});
	m_dispatches++;
	return m_parts->pipe.Push(PacketKind::Dispatch, &packet, sizeof(packet));
}

bool GpuV2Backend::SubmitUpload(const UploadDesc& desc) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr) {
		return false;
	}
	const BufferBinding buffer {.guest_address = desc.range.address, .size = desc.range.size};
	if (!PrepareBuffers(&buffer, 1) ||
	    (desc.mapping_gen != 0 &&
	     desc.mapping_gen != m_parts->memory.MappingGeneration(desc.range.address))) {
		return false; // Meant for memory that is gone.
	}
	const UploadPacket packet {desc.range, m_next_op++};
	return m_parts->pipe.Push(PacketKind::Upload, &packet, sizeof(packet));
}

void GpuV2Backend::ArmLazyLinearImage(uint64_t image_id, GuestRange range) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || range.size > VkExecutor::IMAGE_BYTES || !Usable(range)) {
		return;
	}
	const uint64_t mapping_gen = m_parts->memory.MappingGeneration(range.address);
	const uint64_t seq         = CommitWrite(range, mapping_gen, {.kind = OwnerKind::LazyImage});
	// The tick is not known yet. The download asks the tracker for it.
	const bool lazy = m_parts->readbacks.ArmLazyImage(
	    {.image_id = image_id, .range = range, .mapping_gen = mapping_gen, .writer_seq = seq});
	if (!lazy) {
		m_owned.Set(range, {.seq = seq, .kind = OwnerKind::CopiedImage});
	}
	m_next_op++;
	const ImageWritePacket packet {image_id, range, seq, !lazy};
	(void)m_parts->pipe.Push(PacketKind::Custom, &packet, sizeof(packet));
}

// ---------------------------------------------------------------------------------------------------------
// Back to the guest

void GpuV2Backend::SubmitAll(uint32_t reason) {
	m_parts->pipe.Drain(reason);
	m_parts->executor.Flush();
}

std::vector<GpuV2Backend::OwnedPiece> GpuV2Backend::OwnedPieces(GuestRange range) const {
	std::vector<OwnedPiece> pieces;
	m_owned.ForEach(range,
	                [&](const GuestRange& piece, const Owner& owner) { pieces.push_back({piece, owner}); });
	return pieces;
}

// The bytes of this write are in guest memory now.
void GpuV2Backend::Release(GuestRange range, uint64_t seq) {
	auto& tracker = m_parts->tracker;
	m_owned.EraseIf(range, [&](const Owner& owner) { return owner.seq == seq; });
	const auto left = tracker.OwnedRanges(seq);
	if (std::ranges::all_of(left, [&](const GuestRange& piece) { return Contains(range, piece); })) {
		m_parts->executor.Poll();
		tracker.MarkCpuVisible(seq);
	} else {
		// Only a part of the write. For the tracker it is as if the CPU had stored these bytes.
		tracker.HandleCpuWrite(range, m_parts->memory.MappingGeneration(range.address));
	}
	const auto pages = PageGuard::WholePages(range);
	for (uint64_t page = pages.address; page < pages.address + pages.size; page += PageGuard::PAGE_BYTES) {
		const GuestRange whole {page, PageGuard::PAGE_BYTES};
		if (!m_owned.Overlaps(whole) &&
		    tracker.IsPageSafeToExpose(page, whole.size, m_parts->memory.MappingGeneration(page))) {
			m_parts->guard.Set(whole, PageGuard::NoWrite);
		}
	}
}

bool GpuV2Backend::WaitForWriter(uint64_t seq, GuestRange range, uint64_t mapping_gen) {
	auto& tracker = m_parts->tracker;
	auto  record  = tracker.LatestWriteCovering(range, mapping_gen);
	if (record && record->writer_seq == seq && record->state < WriteState::Submitted) {
		SubmitAll(DrainReadback);
		record = tracker.LatestWriteCovering(range, mapping_gen);
	}
	if (!record || record->writer_seq != seq || record->state < WriteState::Submitted) {
		return false;
	}
	if (record->state == WriteState::Submitted) {
		if (!m_parts->vk.WaitTimeline(record->queue, record->tick)) {
			return false;
		}
		m_parts->executor.Poll();
	}
	return true;
}

bool GpuV2Backend::ReadScalar(GuestRange range, uint64_t seq, uint64_t mapping_gen) {
	if (!WaitForWriter(seq, range, mapping_gen)) {
		return false;
	}
	std::array<uint8_t, 8> word {};
	auto&                  executor = m_parts->executor;
	if (!m_parts->readbacks.TryReadExact(
	        range.address, static_cast<uint32_t>(range.size), mapping_gen, seq,
	        m_parts->vk.CompletedTimeline(QueueKind::Graphics),
	        m_parts->vk.CompletedTimeline(QueueKind::AsyncCompute), word.data(),
	        [&](uint64_t offset, uint64_t size) { executor.InvalidateRing(offset, size); })) {
		return false;
	}
	m_parts->memory.Write(range.address, word.data(), range.size);
	Release(range, seq);
	return true;
}

bool GpuV2Backend::BringImages(GuestRange range, uint64_t mapping_gen) {
	const auto download = [&](const LazyImageEntry& entry, void* dst, uint64_t size) {
		SubmitAll(DrainReadback);
		return m_parts->executor.ReadImage(entry.image_id, dst, size);
	};
	const auto publish = [&](const LazyImageEntry& entry, const void* src, uint64_t /*size*/) {
		const auto* bytes = static_cast<const uint8_t*>(src);
		for (const auto& piece: OwnedPieces(entry.range)) {
			if (piece.owner.seq != entry.writer_seq) {
				continue;
			}
			m_parts->memory.Write(piece.range.address, bytes + (piece.range.address - entry.range.address),
			                      piece.range.size);
			// A buffer there still has what was in guest memory before.
			m_parts->executor.MarkCpuDirty(piece.range, m_next_op);
			Release(piece.range, entry.writer_seq);
		}
	};
	bool promoted = false;
	return m_parts->readbacks.HandleCpuReadFault(range, mapping_gen, download, promoted, publish);
}

void GpuV2Backend::PublishCopies() {
	for (const auto& copy: m_parts->executor.TakeCopiedImages()) {
		for (const auto& piece: OwnedPieces(copy.range)) {
			if (piece.owner.seq != copy.writer_seq) {
				continue; // Something newer is there.
			}
			m_parts->memory.Write(piece.range.address,
			                      copy.bytes.data() + (piece.range.address - copy.range.address),
			                      piece.range.size);
			m_parts->executor.MarkCpuDirty(piece.range, m_next_op);
			Release(piece.range, copy.writer_seq);
		}
	}
}

bool GpuV2Backend::BringBack(GuestRange range, uint64_t mapping_gen, ReadbackResult& result) {
	const auto pieces = OwnedPieces(range);
	for (const auto& piece: pieces) {
		result.writer_seq = std::max(result.writer_seq, piece.owner.seq);
	}
	if (pieces.size() == 1 && pieces[0].owner.scalar && pieces[0].range == range &&
	    (range.size == 4 || range.size == 8) && ReadScalar(range, pieces[0].owner.seq, mapping_gen)) {
		result.from_scalar_ring = true;
		return true;
	}
	if (std::ranges::any_of(pieces, [](const auto& piece) { return piece.owner.kind == OwnerKind::LazyImage; })) {
		result.from_lazy_image = BringImages(range, mapping_gen);
	}
	for (const auto& piece: pieces) {
		if (piece.owner.kind == OwnerKind::CopiedImage) {
			m_parts->pipe.Drain(DrainReadback);
			m_parts->executor.WaitCopiedImage(piece.owner.seq);
			PublishCopies();
		} else if (piece.owner.kind == OwnerKind::Buffer) {
			// The loops above never change what a buffer owns.
			std::vector<uint8_t> bytes(piece.range.size);
			SubmitAll(DrainReadback);
			if (!m_parts->executor.ReadBuffer(piece.range, bytes.data())) {
				return false;
			}
			m_demand_reads++;
			m_parts->memory.Write(piece.range.address, bytes.data(), bytes.size());
			Release(piece.range, piece.owner.seq);
		}
	}
	return !m_owned.Overlaps(range);
}

bool GpuV2Backend::RequestReadback(uint64_t guest_addr, void* dst, uint32_t size, ReadbackResult* out_result) {
	const uint64_t   start = NowNs();
	ReadbackResult   result;
	std::scoped_lock lock {m_mutex};
	const GuestRange range {guest_addr, size};
	if (m_parts != nullptr && size != 0 && m_parts->memory.IsMapped(guest_addr, size)) {
		const bool owned = m_owned.Overlaps(range);
		result.ok        = !owned || BringBack(range, m_parts->memory.MappingGeneration(guest_addr), result);
		result.ok        = result.ok && m_parts->memory.Read(guest_addr, dst, size);
		result.wait_us   = static_cast<double>(NowNs() - start) / 1e3;
		if (owned) {
			m_waited_reads++;
			m_read_wait_us += result.wait_us;
		}
	}
	if (out_result != nullptr) {
		*out_result = result;
	}
	return result.ok;
}

void GpuV2Backend::NotifyCpuWriteFault(GuestRange range) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || range.Empty()) {
		return;
	}
	const uint64_t mapping_gen = m_parts->memory.MappingGeneration(range.address);
	const auto     pages       = PageGuard::WholePages(range);
	m_owned.Erase(range);
	m_parts->tracker.HandleCpuWrite(range, mapping_gen);
	m_parts->readbacks.InvalidateRange(range);
	if (m_owned.Overlaps(pages)) {
		// The pages open as a whole, so the GPU's bytes beside the store have to be there first.
		ReadbackResult ignored;
		if (!BringBack(pages, mapping_gen, ignored)) {
			return; // Better a guest that hangs here than one that reads wrong bytes.
		}
	}
	// Later stores to these pages do not fault, so all of their bytes count as new.
	m_parts->executor.MarkCpuDirty(pages, m_next_op);
	m_parts->guard.Set(pages, PageGuard::Open);
}

void GpuV2Backend::NotifyUnmap(GuestRange range) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || range.Empty()) {
		return;
	}
	m_parts->pipe.Drain(DrainGuestRequest);
	m_parts->executor.DropRange(range, m_next_op);
	m_parts->tracker.HandleUnmap(range);
	m_parts->readbacks.HandleUnmap(range);
	m_parts->guard.Forget(range);
	m_owned.Erase(range);
	m_backing_gen++;
}

void GpuV2Backend::Flush() {
	std::scoped_lock lock {m_mutex};
	if (m_parts != nullptr) {
		(void)m_parts->pipe.Push(PacketKind::Flush, nullptr, 0);
	}
}

void GpuV2Backend::WaitIdle() {
	std::scoped_lock lock {m_mutex};
	if (m_parts != nullptr) {
		SubmitAll(DrainSubmissionEnd);
		m_parts->vk.WaitIdle();
		m_parts->executor.Poll();
		m_parts->timeline.CollectCompleted();
	}
}

// ---------------------------------------------------------------------------------------------------------
// Numbers

BackendStats GpuV2Backend::GetStats() const {
	BackendStats     stats;
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr) {
		return stats;
	}
	m_parts->pipe.Drain(DrainOther);
	m_parts->timeline.CollectCompleted();
	const auto   pipe     = m_parts->pipe.GetStats();
	const auto   push     = m_parts->executor.GetPushStats();
	const auto   slabs    = m_parts->slabs.GetStats();
	const auto   readback = m_parts->readbacks.GetStats();
	auto         gpu      = m_parts->timeline.GetTotals();
	const double frames   = static_cast<double>(std::max<uint64_t>(m_frames, 1));
	const double gpu_frames = static_cast<double>(std::max<uint64_t>(gpu.frames_collected, 1));

	stats.frames           = m_frames;
	stats.draws            = m_draws;
	stats.dispatches       = m_dispatches;
	stats.async_dispatches = m_parts->executor.AsyncDispatches();
	stats.avg_frame_ms     = m_frames != 0 ? static_cast<double>(m_last_frame_ns - m_first_frame_ns) / 1e6 / frames : 0.0;
	stats.stage_a_ms       = static_cast<double>(m_stage_a_ns) / 1e6 / frames;
	stats.stage_b_ms       = static_cast<double>(pipe.consumer_busy_ns) / 1e6 / frames;
	stats.handover_avg_us  = pipe.HandoverAvgUs();

	stats.gpu_graphics_busy_ms = gpu.graphics_busy_ms / gpu_frames;
	stats.gpu_async_busy_ms    = gpu.async_busy_ms / gpu_frames;
	stats.gpu_overlap_ms       = gpu.overlap_ms / gpu_frames;
	stats.gpu_union_busy_ms    = gpu.union_busy_ms / gpu_frames;
	stats.gpu_idle_gap_ms      = gpu.idle_gap_ms / gpu_frames;

	stats.push_full_count        = push.full_pushes;
	stats.push_incremental_count = push.incremental_pushes;
	stats.push_skipped_bindings  = push.skipped_bindings;
	stats.push_verify_mismatches = push.verify_mismatches;

	stats.warmup_vk_allocs  = slabs.warmup_vk_allocs;
	stats.runtime_vk_allocs = slabs.runtime_vk_allocs;
	stats.vram_slab_bytes   = slabs.slab_bytes;
	stats.vram_active_bytes = slabs.active_bytes;
	stats.vram_slack_bytes  = slabs.slack_bytes;

	stats.readback_demand_count     = m_demand_reads;
	stats.readback_scalar_ring_hits = readback.ring_hits;
	stats.readback_lazy_promotions  = readback.lazy_promotions;
	stats.readback_stale_rejections = readback.stale_rejections;
	stats.readback_avg_wait_us =
	    m_waited_reads != 0 ? m_read_wait_us / static_cast<double>(m_waited_reads) : 0.0;
	stats.top_passes = std::move(gpu.top_passes);
	return stats;
}

bool GpuV2Backend::HasAsyncCompute() const {
	std::scoped_lock lock {m_mutex};
	return m_parts != nullptr && m_config.async_compute && m_parts->vk.HasDedicatedCompute();
}

std::string GpuV2Backend::DeviceName() const {
	std::scoped_lock lock {m_mutex};
	return m_parts != nullptr ? m_parts->vk.DeviceName() : std::string {};
}

uint64_t GpuV2Backend::FailedOps() const {
	std::scoped_lock lock {m_mutex};
	return m_parts != nullptr ? m_parts->executor.FailedOps() : 0;
}

uint32_t GpuV2Backend::ValidationErrors() const {
	std::scoped_lock lock {m_mutex};
	return m_parts != nullptr ? m_parts->vk.ValidationErrors() : 0;
}

bool GpuV2Backend::ValidationActive() const {
	std::scoped_lock lock {m_mutex};
	return m_parts != nullptr && m_parts->vk.ValidationActive();
}

CpuStageSummary GpuV2Backend::CpuStages() const {
	std::scoped_lock lock {m_mutex};
	return m_parts != nullptr ? m_parts->sampler.GetSummary() : CpuStageSummary {};
}

std::unique_ptr<IGpuBackend> CreateGpuV2Backend() {
	return std::make_unique<GpuV2Backend>();
}

} // namespace Kyty::GpuV2
