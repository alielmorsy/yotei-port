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
	    !parts->timeline.Initialize(parts->vk, config, err) || !parts->executor.Initialize(config, static_heap_for_tests, err)) {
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
	m_heap_images.assign(m_parts->executor.HeapSlots(), 0);
	m_label_stop   = false;
	m_label_thread = std::thread([this] { RunLabels(); });
	return true;
}

void GpuV2Backend::Shutdown() {
	std::thread labels;
	{
		std::unique_lock lock {m_mutex};
		WaitForBringing(lock);
		if (m_parts == nullptr) {
			return;
		}
		m_parts->pipe.Stop();
		m_parts->executor.Flush();
		m_parts->vk.WaitIdle();
		StoreDoneLabels();
		std::scoped_lock label_lock {m_label_mutex};
		m_label_stop = true;
		labels       = std::move(m_label_thread);
	}
	// It may wait for m_mutex right now, so nobody can hold that here.
	m_label_wake.notify_all();
	if (labels.joinable()) {
		labels.join();
	}
	std::unique_lock lock {m_mutex};
	WaitForBringing(lock);
	if (m_parts == nullptr) {
		return; // Another thread was faster.
	}
	m_parts->guard.OpenAll();
	m_parts.reset();
	m_owned.Clear();
	m_labels.clear();
	m_next_op        = 1;
	m_last_seq       = 0;
	m_images_at      = {};
	m_deferred       = false;
	m_labels_stored  = 0;
	m_frames         = 0;
	m_draws          = 0;
	m_dispatches     = 0;
	m_in_frame       = false;
	m_stage_a_ns     = 0;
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
		case PacketKind::Custom:
			switch (static_cast<CustomPacket>(header.flags)) {
				case CustomPacket::ImageWrite:
					executor.WriteImage(*static_cast<const ImageWritePacket*>(payload));
					break;
				case CustomPacket::HeapSlot:
					executor.SetHeapSlot(*static_cast<const HeapSlotPacket*>(payload));
					break;
				case CustomPacket::DrawIndirect: {
					const auto& packet = *static_cast<const DrawIndirectPacket*>(payload);
					handover(packet.op);
					executor.DrawIndirect(packet);
					break;
				}
				case CustomPacket::DispatchIndirect: {
					const auto& packet = *static_cast<const DispatchIndirectPacket*>(payload);
					handover(packet.op);
					executor.DispatchIndirect(packet);
					break;
				}
				case CustomPacket::Label: LabelRecorded(static_cast<const LabelPacket*>(payload)->id); break;
			}
			break;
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
	CopyDeferred();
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

bool GpuV2Backend::PushCustom(CustomPacket kind, const void* payload, uint32_t size) {
	return m_parts->pipe.Push(PacketKind::Custom, payload, size, static_cast<uint16_t>(kind));
}

// An image that the GPU wrote is not in the buffer that covers its memory, so it takes the way over the guest.
bool GpuV2Backend::PrepareBuffers(Lock& lock, std::initializer_list<std::span<const BufferBinding>> lists) {
	// Once one was brought back, those before it may have changed.
	for (bool again = true; again;) {
		again = false;
		for (const auto& list: lists) {
			for (const auto& buffer: list) {
				const GuestRange range {buffer.guest_address, buffer.size};
				if (!Usable(range)) {
					return false;
				}
				if (!m_images_at.Overlaps(range)) [[likely]] {
					continue;
				}
				bool image = false;
				m_owned.ForEach(range, [&](const GuestRange&, const Owner& owner) {
					image |= owner.kind != OwnerKind::Buffer;
				});
				if (image) [[unlikely]] {
					ReadbackResult ignored;
					if (!BringBack(lock, range, m_parts->memory.MappingGeneration(range.address), ignored)) {
						return false;
					}
					again = true;
				}
			}
		}
	}
	return true;
}

uint64_t GpuV2Backend::CommitWrite(GuestRange range, uint64_t mapping_gen, Owner owner) {
	auto& tracker = m_parts->tracker;
	owner.seq     = tracker.RegisterPreparedWrite(range, mapping_gen, m_backing_gen);
	m_last_seq    = owner.seq;
	// Closed first: from the commit on, the guest must not see its old bytes.
	m_parts->guard.Set(range, PageGuard::Closed);
	tracker.CommitWrite(owner.seq);
	m_owned.Set(range, owner);
	return owner.seq;
}

// Whether the built-in shaders can do it.
template <typename Desc>
bool GpuV2Backend::ValidDraw(const Desc& desc) const {
	if (desc.buffer_count > 1 || desc.image_count > MAX_IMAGE_BINDINGS) {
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
	// It must not sample what it draws to.
	for (uint32_t i = 0; i < desc.image_count && target != nullptr; ++i) {
		if (!desc.images[i].writable && desc.images[i].image_id == target->image_id) {
			return false;
		}
	}
	if (desc.use_image_heap) {
		for (const uint32_t slot: desc.heap_image_indices) {
			if (slot >= m_heap_images.size() ||
			    (target != nullptr && m_heap_images[slot] != 0 && m_heap_images[slot] == target->image_id)) {
				return false;
			}
		}
	}
	return true;
}

bool GpuV2Backend::SubmitDraw(const DrawDesc& desc) {
	std::unique_lock lock {m_mutex};
	if (m_parts == nullptr || !ValidDraw(desc)) {
		return false;
	}
	CopyDeferred();
	// The slots of the heap may have changed while it waited.
	if (!PrepareBuffers(lock, {{desc.buffers.data(), desc.buffer_count}}) ||
	    (desc.use_image_heap && !ValidDraw(desc))) {
		return false;
	}
	const DrawPacket packet {desc, m_next_op++};
	m_draws++;
	return m_parts->pipe.Push(PacketKind::Draw, &packet, sizeof(packet));
}

bool GpuV2Backend::SubmitDrawIndirect(const IndirectDrawDesc& desc) {
	std::unique_lock lock {m_mutex};
	if (m_parts == nullptr || !ValidDraw(desc) || desc.draw_count == 0 ||
	    (desc.draw_count > 1 && (desc.stride < sizeof(VkDrawIndirectCommand) || desc.stride % 4 != 0)) ||
	    (desc.count_addr != 0 && (!m_parts->vk.SupportsDrawIndirectCount() ||
	                              desc.stride < sizeof(VkDrawIndirectCommand) || desc.stride % 4 != 0))) {
		return false;
	}
	CopyDeferred();
	const auto          arguments = IndirectDrawArguments(desc);
	const BufferBinding args {.guest_address = arguments.address, .size = arguments.size};
	const BufferBinding count {.guest_address = desc.count_addr, .size = sizeof(uint32_t)};
	if (!PrepareBuffers(lock, {{desc.buffers.data(), desc.buffer_count}, {&args, 1},
	                           {&count, desc.count_addr != 0 ? size_t {1} : 0}}) ||
	    (desc.use_image_heap && !ValidDraw(desc))) {
		return false;
	}
	const DrawIndirectPacket packet {desc, m_next_op++};
	m_draws++;
	return PushCustom(CustomPacket::DrawIndirect, &packet, sizeof(packet));
}

// Checks the dispatch and notes what it writes.
template <typename Packet, typename Desc>
bool GpuV2Backend::CommitDispatch(Lock& lock, const Desc& desc, Packet& packet,
                                  std::span<const BufferBinding> arguments) {
	if (desc.buffer_count == 0 || desc.buffer_count > 2 || desc.image_count > 1) {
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
	CopyDeferred();
	// Nothing takes the write back once it is noted, so the pipe has to take the packet then.
	if (!PrepareBuffers(lock, {{desc.buffers.data(), desc.buffer_count}, arguments}) ||
	    !m_parts->pipe.Accepts(sizeof(packet))) {
		return false;
	}
	packet.desc        = desc;
	packet.op          = m_next_op++;
	packet.mapping_gen = m_parts->memory.MappingGeneration(written.address);
	packet.writer_seq  = CommitWrite(written, packet.mapping_gen,
	                                 {.kind   = OwnerKind::Buffer,
	                                  .scalar = desc.scalar_publish_addr != 0 && m_config.scalar_publish_ring});
	m_dispatches++;
	return true;
}

bool GpuV2Backend::SubmitDispatch(const DispatchDesc& desc) {
	std::unique_lock lock {m_mutex};
	DispatchPacket   packet;
	return m_parts != nullptr && CommitDispatch(lock, desc, packet) &&
	       m_parts->pipe.Push(PacketKind::Dispatch, &packet, sizeof(packet));
}

bool GpuV2Backend::SubmitDispatchIndirect(const IndirectDispatchDesc& desc) {
	std::unique_lock lock {m_mutex};
	if (m_parts == nullptr ||
	    (desc.convert_thread_counts && (desc.local_x == 0 || desc.local_y == 0 || desc.local_z == 0))) {
		return false;
	}
	const BufferBinding    args {.guest_address = desc.args_addr, .size = sizeof(VkDispatchIndirectCommand)};
	DispatchIndirectPacket packet;
	return CommitDispatch(lock, desc, packet, {&args, 1}) &&
	       PushCustom(CustomPacket::DispatchIndirect, &packet, sizeof(packet));
}

bool GpuV2Backend::RegisterImageHeapSlot(uint32_t slot, uint64_t image_id, uint64_t guest_address) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || slot >= m_heap_images.size()) {
		return false;
	}
	m_heap_images[slot] = image_id;
	const HeapSlotPacket packet {slot, image_id, guest_address};
	return PushCustom(CustomPacket::HeapSlot, &packet, sizeof(packet));
}

bool GpuV2Backend::SubmitUpload(const UploadDesc& desc) {
	std::unique_lock lock {m_mutex};
	if (m_parts == nullptr) {
		return false;
	}
	CopyDeferred();
	const BufferBinding buffer {.guest_address = desc.range.address, .size = desc.range.size};
	if (!PrepareBuffers(lock, {{&buffer, 1}}) ||
	    (desc.mapping_gen != 0 &&
	     desc.mapping_gen != m_parts->memory.MappingGeneration(desc.range.address))) {
		return false; // Meant for memory that is gone.
	}
	const UploadPacket packet {desc.range, m_next_op++};
	return m_parts->pipe.Push(PacketKind::Upload, &packet, sizeof(packet));
}

void GpuV2Backend::ArmLazyLinearImage(uint64_t image_id, GuestRange range) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || range.size > VkExecutor::IMAGE_BYTES || !Usable(range) ||
	    !m_parts->pipe.Accepts(sizeof(ImageWritePacket))) {
		return;
	}
	const uint64_t mapping_gen = m_parts->memory.MappingGeneration(range.address);
	const uint64_t seq         = CommitWrite(range, mapping_gen, {.kind = OwnerKind::LazyImage});
	const uint64_t end         = range.address + range.size;
	const uint64_t old_end     = m_images_at.address + m_images_at.size;
	m_images_at.address        = m_images_at.Empty() ? range.address : std::min(m_images_at.address, range.address);
	m_images_at.size           = std::max(end, old_end) - m_images_at.address;
	// The tick is not known yet. The download asks the tracker for it.
	const bool lazy = m_parts->readbacks.ArmLazyImage(
	    {.image_id = image_id, .range = range, .mapping_gen = mapping_gen, .writer_seq = seq});
	if (!lazy) {
		m_owned.Set(range, {.seq = seq, .kind = OwnerKind::CopiedImage});
	}
	m_next_op++;
	const ImageWritePacket packet {image_id, range, seq, !lazy};
	(void)PushCustom(CustomPacket::ImageWrite, &packet, sizeof(packet));
}

// ---------------------------------------------------------------------------------------------------------
// Labels of the compute queue

bool GpuV2Backend::SubmitAsyncLabel(const AsyncLabelDesc& desc) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || (desc.width != 4 && desc.width != 8) || !Usable({desc.guest_addr, desc.width})) {
		return false;
	}
	CopyDeferred();
	const Label label {.id          = m_next_label++,
	                   .desc        = desc,
	                   .mapping_gen = m_parts->memory.MappingGeneration(desc.guest_addr),
	                   .writer_seq  = m_last_seq};
	if (!desc.after_compute) {
		StoreLabel(label);
		return true;
	}
	{
		std::scoped_lock label_lock {m_label_mutex};
		m_labels.push_back(label);
	}
	const LabelPacket packet {label.id};
	if (!PushCustom(CustomPacket::Label, &packet, sizeof(packet))) {
		std::scoped_lock label_lock {m_label_mutex};
		m_labels.pop_back();
		return false;
	}
	return true;
}

// Stage B.
void GpuV2Backend::LabelRecorded(uint64_t id) {
	const auto [queue, tick] = m_parts->executor.CloseCompute();
	{
		std::scoped_lock lock {m_label_mutex};
		const auto       label = std::ranges::find(m_labels, id, &Label::id);
		if (label == m_labels.end()) {
			return;
		}
		label->queue    = queue;
		label->tick     = tick;
		label->recorded = true;
	}
	m_label_wake.notify_one();
}

// The thread that waits for the compute queue, so that nobody else has to.
void GpuV2Backend::RunLabels() {
	for (;;) {
		Label label;
		{
			std::unique_lock lock {m_label_mutex};
			m_label_wake.wait(lock, [&] { return m_label_stop || (!m_labels.empty() && m_labels.front().recorded); });
			if (m_label_stop) {
				return;
			}
			label = m_labels.front();
		}
		// After a lost device too: a guest that waits for the label for ever is worse.
		(void)m_parts->vk.WaitTimeline(label.queue, label.tick);
		std::scoped_lock lock {m_mutex};
		StoreDoneLabels();
	}
}

// Those at the front whose work is done.
void GpuV2Backend::StoreDoneLabels() {
	for (;;) {
		Label label;
		{
			std::scoped_lock lock {m_label_mutex};
			if (m_labels.empty() || !m_labels.front().recorded ||
			    (m_labels.front().tick > m_parts->vk.CompletedTimeline(m_labels.front().queue) &&
			     !m_parts->vk.DeviceLost())) {
				return;
			}
			label = m_labels.front();
			m_labels.pop_front();
		}
		StoreLabel(label);
	}
}

// Never waits for the GPU. The store goes around the page protection, as the page may belong to an image.
void GpuV2Backend::StoreLabel(const Label& label) {
	const GuestRange word {label.desc.guest_addr, label.desc.width};
	if (!m_parts->memory.IsMapped(word.address, word.size) ||
	    m_parts->memory.MappingGeneration(word.address) != label.mapping_gen) {
		return; // Its memory is gone.
	}
	m_labels_stored++;
	bool newer = false;
	m_owned.ForEach(word, [&](const GuestRange&, const Owner& owner) { newer |= owner.seq > label.writer_seq; });
	if (newer) {
		return; // The GPU wrote there after the label, and its value is the one to be seen.
	}
	m_deferred |= m_parts->readbacks.ReleaseForAsyncStore(word);
	StorePastProtection(word, label.mapping_gen, &label.desc.value);
}

void GpuV2Backend::StorePastProtection(GuestRange range, uint64_t mapping_gen, const void* data) {
	m_owned.Erase(range);
	m_parts->tracker.HandleCpuWrite(range, mapping_gen);
	for (const uint64_t image: m_parts->readbacks.NotifyCpuStoreRange(range, mapping_gen)) {
		m_parts->executor.MarkImageDirty(image, range, m_next_op);
	}
	m_parts->memory.Write(range.address, data, range.size);
	m_parts->executor.MarkCpuDirty(range, m_next_op);
}

// The copy of a store to a linear image takes whole texels from guest memory. Whether that has old bytes there.
bool GpuV2Backend::CutsOwnedTexel(GuestRange range, uint64_t mapping_gen) const {
	constexpr uint64_t TEXEL = VkExecutor::TEXEL_BYTES;
	const uint64_t     end   = range.address + range.size;
	const GuestRange   head {range.address / TEXEL * TEXEL, range.address % TEXEL};
	const GuestRange   tail {end, (TEXEL - end % TEXEL) % TEXEL};
	return (m_owned.Overlaps(head) || m_owned.Overlaps(tail)) &&
	       m_parts->readbacks.HasTrackedLinearImage({head.address, tail.address + tail.size - head.address},
	                                                mapping_gen);
}

bool GpuV2Backend::StoreInPlace(uint64_t guest_addr, const void* data, uint64_t size) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || size == 0 || !m_parts->memory.IsMapped(guest_addr, size)) {
		return false;
	}
	const GuestRange range {guest_addr, size};
	const uint64_t   mapping_gen = m_parts->memory.MappingGeneration(guest_addr);
	const bool       owned       = m_owned.Overlaps(range);
	if (CutsOwnedTexel(range, mapping_gen)) [[unlikely]] {
		return false;
	}
	StorePastProtection(range, mapping_gen, data);
	if (owned) {
		Expose(range); // It may have been the last the GPU had there.
	}
	return true;
}

bool GpuV2Backend::OpenHotPage(GuestRange written) {
	std::scoped_lock lock {m_mutex};
	if (m_parts == nullptr || written.Empty()) {
		return false;
	}
	CopyDeferred();
	const uint64_t mapping_gen = m_parts->memory.MappingGeneration(written.address);
	const auto     page        = PageGuard::WholePages(written);
	if (m_owned.Overlaps(page) || !m_parts->tracker.IsPageSafeToExpose(page.address, page.size, mapping_gen) ||
	    m_parts->readbacks.HasTrackedLinearImage(page, mapping_gen)) {
		return false;
	}
	// Nobody sees the stores that come now, so what is noted about the page ends here.
	(void)m_parts->readbacks.NotifyCpuStoreRange(page, mapping_gen);
	m_parts->executor.MarkCpuDirty(page, m_next_op);
	m_parts->guard.Set(page, PageGuard::Open);
	return true;
}

// The images that lay in the page of a label. They are copied back with the work that comes now.
void GpuV2Backend::CopyDeferred() {
	if (!m_deferred) [[likely]] {
		return;
	}
	m_deferred = false;
	for (const auto& entry: m_parts->readbacks.TakeDeferredCopies()) {
		bool owned = false;
		for (const auto& piece: OwnedPieces(entry.range)) {
			if (piece.owner.seq == entry.writer_seq) {
				m_owned.Set(piece.range, {.seq = entry.writer_seq, .kind = OwnerKind::CopiedImage});
				owned = true;
			}
		}
		if (owned) {
			m_next_op++;
			const ImageWritePacket packet {entry.image_id, entry.range, entry.writer_seq, true};
			(void)PushCustom(CustomPacket::ImageWrite, &packet, sizeof(packet));
		}
	}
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
	Expose(range);
}

// Lets the guest load from those pages in which nothing of the GPU is missing any more.
void GpuV2Backend::Expose(GuestRange range) {
	const auto pages = PageGuard::WholePages(range);
	for (uint64_t page = pages.address; page < pages.address + pages.size; page += PageGuard::PAGE_BYTES) {
		const GuestRange whole {page, PageGuard::PAGE_BYTES};
		if (!m_owned.Overlaps(whole) &&
		    m_parts->tracker.IsPageSafeToExpose(page, whole.size, m_parts->memory.MappingGeneration(page))) {
			m_parts->guard.Set(whole, PageGuard::NoWrite);
		}
	}
}

// For waits that need nothing but the card. Before it goes on, the caller has to look again at all it knew.
template <typename Fn>
void GpuV2Backend::WaitUnlocked(Lock& lock, Fn&& wait) {
	if (m_keep_lock) [[unlikely]] {
		wait();
		return;
	}
	lock.unlock();
	wait();
	lock.lock();
}

void GpuV2Backend::WaitForBringing(Lock& lock) {
	m_bringing_done.wait(lock, [&] { return !m_bringing; });
}

bool GpuV2Backend::WaitForWriter(Lock& lock, uint64_t seq, GuestRange range, uint64_t mapping_gen) {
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
		bool done = false;
		WaitUnlocked(lock, [&] { done = m_parts->vk.WaitTimeline(record->queue, record->tick); });
		if (!done) {
			return false;
		}
		m_parts->executor.Poll();
	}
	return true;
}

// False too if something else is there after the wait.
bool GpuV2Backend::ReadScalar(Lock& lock, GuestRange range, uint64_t seq, uint64_t mapping_gen) {
	if (!WaitForWriter(lock, seq, range, mapping_gen) ||
	    m_parts->memory.MappingGeneration(range.address) != mapping_gen) {
		return false;
	}
	const auto owned = m_owned.FirstPiece(range);
	if (!owned || owned->first != range || owned->second.seq != seq) {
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

// Puts those of the range's bytes in guest memory that this write still owns.
void GpuV2Backend::WriteOwned(GuestRange range, uint64_t seq, const uint8_t* bytes) {
	for (const auto& piece: OwnedPieces(range)) {
		if (piece.owner.seq != seq) {
			continue; // Something newer is there.
		}
		m_parts->memory.Write(piece.range.address, bytes + (piece.range.address - range.address), piece.range.size);
		if (piece.owner.kind != OwnerKind::Buffer) {
			// A buffer there still has what was in guest memory before.
			m_parts->executor.MarkCpuDirty(piece.range, m_next_op);
		}
		Release(piece.range, seq);
	}
}

// At most READBACK_BYTES. True if the copy came, even if newer bytes had replaced all of it meanwhile.
bool GpuV2Backend::ReadBuffer(Lock& lock, GuestRange range, uint64_t seq, uint64_t mapping_gen) {
	auto& executor = m_parts->executor;
	SubmitAll(DrainReadback);
	if (!executor.StartReadBuffer(range)) {
		return false;
	}
	std::vector<uint8_t> bytes(range.size);
	bool                 read = false;
	WaitUnlocked(lock, [&] { read = executor.FinishRead(bytes.data(), bytes.size()); });
	if (!read || m_parts->memory.MappingGeneration(range.address) != mapping_gen) {
		return false;
	}
	m_demand_reads++;
	WriteOwned(range, seq, bytes.data());
	return true;
}

bool GpuV2Backend::BringImages(Lock& lock, GuestRange range, uint64_t mapping_gen) {
	// The manager holds none of its locks here, and publishes with m_mutex held.
	const auto download = [&](const LazyImageEntry& entry, void* dst, uint64_t size) {
		SubmitAll(DrainReadback);
		if (!m_parts->executor.StartReadImage(entry.image_id, size)) {
			return false;
		}
		bool read = false;
		WaitUnlocked(lock, [&] { read = m_parts->executor.FinishRead(dst, size); });
		return read;
	};
	const auto publish = [&](const LazyImageEntry& entry, const void* src, uint64_t /*size*/) {
		WriteOwned(entry.range, entry.writer_seq, static_cast<const uint8_t*>(src));
	};
	bool promoted = false;
	return m_parts->readbacks.HandleCpuReadFault(range, mapping_gen, download, promoted, publish);
}

void GpuV2Backend::PublishCopies() {
	for (const auto& copy: m_parts->executor.TakeCopiedImages()) {
		WriteOwned(copy.range, copy.writer_seq, copy.bytes.data());
	}
}

bool GpuV2Backend::BringPieces(Lock& lock, GuestRange range, uint64_t mapping_gen, ReadbackResult& result) {
	const uint64_t                               asked    = m_last_seq;
	bool                                         try_ring = true;
	std::optional<std::pair<GuestRange, Owner>> before;
	for (;;) {
		CopyDeferred(); // Labels may have come during the last wait.
		if (m_parts->memory.MappingGeneration(range.address) != mapping_gen) {
			return false;
		}
		const auto piece = m_owned.FirstPiece(range);
		if (!piece) {
			return true;
		}
		const auto [at, owner] = *piece;
		if (before && before->first.address == at.address && before->second.seq == owner.seq &&
		    before->second.kind == owner.kind) {
			return false; // It cannot be had.
		}
		result.writer_seq = std::max(result.writer_seq, owner.seq);
		m_keep_lock       = owner.seq > asked; // Else a thread that writes again and again keeps this one here.
		if (try_ring && owner.scalar && at == range && (range.size == 4 || range.size == 8)) {
			try_ring                = false;
			result.from_scalar_ring = ReadScalar(lock, range, owner.seq, mapping_gen);
			continue;
		}
		before = piece;
		switch (owner.kind) {
			case OwnerKind::LazyImage: result.from_lazy_image |= BringImages(lock, range, mapping_gen); break;
			case OwnerKind::CopiedImage: {
				m_parts->pipe.Drain(DrainReadback);
				if (const uint64_t tick = m_parts->executor.SubmitCopiedImage(owner.seq); tick != 0) {
					WaitUnlocked(lock, [&] { (void)m_parts->vk.WaitTimeline(QueueKind::Graphics, tick); });
					m_parts->pipe.Drain(DrainReadback);
				}
				m_parts->executor.CollectCopies();
				PublishCopies();
				break;
			}
			case OwnerKind::Buffer:
				if (!ReadBuffer(lock, {at.address, std::min(at.size, VkExecutor::READBACK_BYTES)}, owner.seq,
				                mapping_gen)) {
					return false;
				}
				break;
		}
	}
}

bool GpuV2Backend::BringBack(Lock& lock, GuestRange range, uint64_t mapping_gen, ReadbackResult& result) {
	WaitForBringing(lock);
	if (m_parts == nullptr) {
		return false;
	}
	m_bringing    = true;
	const bool ok = BringPieces(lock, range, mapping_gen, result);
	m_keep_lock   = false;
	m_bringing    = false;
	m_bringing_done.notify_all();
	return ok;
}

bool GpuV2Backend::RequestReadback(uint64_t guest_addr, void* dst, uint32_t size, ReadbackResult* out_result) {
	const uint64_t   start = NowNs();
	ReadbackResult   result;
	std::unique_lock lock {m_mutex};
	const GuestRange range {guest_addr, size};
	if (m_parts != nullptr && size != 0 && m_parts->memory.IsMapped(guest_addr, size)) {
		CopyDeferred();
		const bool owned = m_owned.Overlaps(range);
		result.ok        = !owned || BringBack(lock, range, m_parts->memory.MappingGeneration(guest_addr), result);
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
	std::unique_lock lock {m_mutex};
	if (m_parts == nullptr || range.Empty()) {
		return;
	}
	CopyDeferred();
	const uint64_t mapping_gen = m_parts->memory.MappingGeneration(range.address);
	const auto     pages       = PageGuard::WholePages(range);
	if (m_owned.Overlaps(pages)) {
		// The pages open as a whole, so the GPU's bytes have to be there first. Those in `range` too: an addition
		// needs them, and the GPU may have written them after the caller looked at the page.
		ReadbackResult ignored;
		if (!BringBack(lock, pages, mapping_gen, ignored)) {
			return; // Better a guest that hangs here than one that reads wrong bytes.
		}
	}
	m_parts->tracker.HandleCpuWrite(range, mapping_gen);
	// Later stores to these pages do not fault, so all of their bytes count as new, for the images there too.
	for (const uint64_t image: m_parts->readbacks.NotifyCpuStoreRange(pages, mapping_gen)) {
		m_parts->executor.MarkImageDirty(image, pages, m_next_op);
	}
	m_parts->executor.MarkCpuDirty(pages, m_next_op);
	m_parts->guard.Set(pages, PageGuard::Open);
}

void GpuV2Backend::NotifyUnmap(GuestRange range) {
	std::unique_lock lock {m_mutex};
	WaitForBringing(lock); // The bytes would land in memory that is gone.
	if (m_parts == nullptr || range.Empty()) {
		return;
	}
	m_parts->pipe.Drain(DrainGuestRequest);
	for (const uint32_t slot: m_parts->executor.DropRange(range, m_next_op)) {
		m_heap_images[slot] = 0;
	}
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
		StoreDoneLabels();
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
	const auto   counts   = m_parts->executor.GetCounts();
	const auto   sampled  = m_parts->sampler.GetSummary();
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
	static_assert(CPU_STAGE_COUNT == static_cast<size_t>(CpuStage::Count));
	for (size_t i = 0; i < stats.cpu_stages.size(); ++i) {
		const auto& stage   = sampled.stages[i];
		stats.cpu_stages[i] = {stage.samples, stage.avg_ns, stage.max_ns, stage.est_ms_per_frame};
	}
	stats.descriptor_pool_binds  = counts.pool_binds;
	stats.image_heap_draws       = counts.heap_draws;
	stats.indirect_draws         = counts.indirect_draws;
	stats.indirect_dispatches    = counts.indirect_dispatches;
	stats.async_labels_completed = m_labels_stored;
	stats.upload_ring_bytes      = counts.upload_bytes;
	stats.upload_ring_waits      = counts.upload_waits;
	stats.top_passes             = std::move(gpu.top_passes);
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

bool GpuV2Backend::UsesDescriptorPools() const {
	std::scoped_lock lock {m_mutex};
	return m_parts != nullptr && m_parts->executor.UsesDescriptorPools();
}

double GpuV2Backend::GpuWaitMs() const {
	std::scoped_lock lock {m_mutex};
	return m_parts != nullptr ? static_cast<double>(m_parts->executor.GpuWaitNs()) / 1e6 : 0.0;
}

std::unique_ptr<IGpuBackend> CreateGpuV2Backend() {
	return std::make_unique<GpuV2Backend>();
}

} // namespace Kyty::GpuV2
