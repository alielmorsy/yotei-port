#pragma once

#include "graphics/gpu_v2/allocator/slabAllocator.h"
#include "graphics/gpu_v2/device/vkDevice.h"
#include "graphics/gpu_v2/exec/intervalMap.h"
#include "graphics/gpu_v2/exec/pageGuard.h"
#include "graphics/gpu_v2/exec/vkExecutor.h"
#include "graphics/gpu_v2/memory/coherenceTracker.h"
#include "graphics/gpu_v2/memory/readbackManager.h"
#include "graphics/gpu_v2/pipe/commandPipe.h"
#include "graphics/gpu_v2/public/backend.h"
#include "graphics/gpu_v2/telemetry/gpuTimeline.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace Kyty::GpuV2 {

// The built-in shaders stand in for those of a game. What they take:
//
// Dispatch: buffer 0 is written, buffer 1 and image 2 are read. Every invocation does `work_iters` rounds of
// work and stores `value` in word `dst_index` of buffer 0.
struct ComputeConstants {
	uint32_t value      = 0;
	uint32_t work_iters = 0;
	uint32_t dst_index  = 0;
	uint32_t keep_mask  = 0; // Leave it 0: it only stops the driver from dropping the work.
	uint32_t group_step = 0; // Else group (x, y, z) writes (x + 16 y + 256 z) * group_step words further on.
	uint32_t pad[3] {};
};
// Draw: buffer 0 and images 1..4 are read. The triangle covers `extent` of the target in each direction, and
// is filled with the RGBA8 texel in word `color_index` of buffer 0. A writable image, of any binding, is the
// target; without one it is a scratch image. With use_image_heap it samples the images of four heap slots
// instead of those at 1..4.
struct DrawConstants {
	float    extent      = 1.0f;
	uint32_t color_index = 0;
	float    tex_weight  = 0.0f; // Leave it 0 for exact colours.
	uint32_t pad         = 0;
};

template <typename Desc, typename Constants>
void SetConstants(Desc& desc, const Constants& constants) {
	static_assert(sizeof(Constants) <= sizeof(desc.push_constants));
	std::memcpy(desc.push_constants, &constants, sizeof(constants));
}

// Stage A: checks commands, notes in guest order what each of them writes, and hands them to VkExecutor on
// the other side of a CommandPipe. Any thread may call any method: one mutex puts them in order.
//
// Bytes the GPU wrote are "owned" by it until they are in guest memory, and their pages are closed. A page
// with a copy on the GPU and nothing owned only faults on stores.
class GpuV2Backend final: public IGpuBackend {
public:
	GpuV2Backend() = default;
	~GpuV2Backend() override { Shutdown(); }
	GpuV2Backend(const GpuV2Backend&)            = delete;
	GpuV2Backend& operator=(const GpuV2Backend&) = delete;

	[[nodiscard]] bool Initialize(const GpuV2Config& config, IGuestMemory& memory, std::string* err) override;
	void               Shutdown() override;

	void BeginFrame(uint64_t frame_index) override;
	void EndFrame() override;

	bool SubmitDraw(const DrawDesc& desc) override;
	bool SubmitDispatch(const DispatchDesc& desc) override;
	bool SubmitUpload(const UploadDesc& desc) override;
	bool SubmitDrawIndirect(const IndirectDrawDesc& desc) override;
	bool SubmitDispatchIndirect(const IndirectDispatchDesc& desc) override;
	// The store comes from a thread of its own, which never makes anybody wait. WaitIdle() has made all of them.
	bool SubmitAsyncLabel(const AsyncLabelDesc& desc) override;
	// Id 0 empties the slot.
	bool RegisterImageHeapSlot(uint32_t slot, uint64_t image_id, uint64_t guest_address) override;

	// The image is a linear one at `range`, and its last draw was submitted. range.size is at most
	// VkExecutor::IMAGE_BYTES.
	void ArmLazyLinearImage(uint64_t image_id, GuestRange range) override;

	// Also puts the bytes in guest memory, and opens the pages if the GPU owns nothing else there.
	bool RequestReadback(uint64_t guest_addr, void* dst, uint32_t size, ReadbackResult* out_result) override;

	// Call it before the store. Brings back what the GPU owns beside it, then opens the pages. The buffers and
	// linear images there get the bytes before the next command that uses them.
	void NotifyCpuWriteFault(GuestRange range) override;
	// Call it before the memory goes away.
	void NotifyUnmap(GuestRange range) override;

	void Flush() override;
	void WaitIdle() override;

	// Waits for the recording of everything submitted. Times are averages of one frame.
	[[nodiscard]] BackendStats GetStats() const override;

	// Beyond IGpuBackend, for tests and the demo.
	[[nodiscard]] bool            HasAsyncCompute() const;
	[[nodiscard]] std::string     DeviceName() const;
	[[nodiscard]] uint64_t        FailedOps() const;
	[[nodiscard]] uint32_t        ValidationErrors() const;
	[[nodiscard]] bool            ValidationActive() const;
	[[nodiscard]] bool            UsesDescriptorPools() const;
	// Of Stage B in all frames so far: its times also hold these waits for the GPU to end an older frame.
	[[nodiscard]] double          GpuWaitMs() const;
	// Set it before Initialize(): the image heap then works as on a driver without descriptor indexing.
	bool static_heap_for_tests = false;

private:
	enum class OwnerKind : uint8_t { Buffer, LazyImage, CopiedImage };
	struct Owner {
		uint64_t  seq    = 0;
		OwnerKind kind   = OwnerKind::Buffer;
		bool      scalar = false; // A word of it goes to the scalar ring.
	};
	struct OwnedPiece {
		GuestRange range;
		Owner      owner;
	};
	// In the order of their creation: each needs those above it.
	struct Parts {
		explicit Parts(const GpuV2Config& config, IGuestMemory& guest)
		    : memory(guest), guard(guest),
		      executor(vk, slabs, timeline, sampler, tracker, readbacks, guest, guard),
		      pipe({.capacity_bytes = uint64_t {config.pipe_capacity_mb} << 20,
		            .spin_us        = config.pipe_spin_us,
		            .enable_stats   = config.pipe_enable_stats}) {}

		IGuestMemory&       memory;
		VkDeviceContext     vk;
		SlabAllocator       slabs;
		GpuTimelineProfiler timeline;
		CpuStageSampler     sampler;
		CoherenceTracker    tracker;
		ReadbackManager     readbacks;
		PageGuard           guard;
		VkExecutor          executor;
		CommandPipe         pipe;
	};

	void Consume(const PacketHeader& header, const void* payload);

	struct Label {
		uint64_t       id = 0;
		AsyncLabelDesc desc;
		uint64_t       mapping_gen = 0;
		uint64_t       writer_seq  = 0; // The last GPU write before it.
		QueueKind      queue       = QueueKind::AsyncCompute;
		uint64_t       tick        = 0;
		bool           recorded    = false; // Queue and tick are known.
	};
	void LabelRecorded(uint64_t id);
	void RunLabels();

	// The caller holds m_mutex.
	void     StoreLabel(const Label& label);
	void     StoreDoneLabels();
	void     CopyDeferred();
	bool     PushCustom(CustomPacket kind, const void* payload, uint32_t size);
	template <typename Desc>
	bool     ValidDraw(const Desc& desc) const;
	template <typename Packet, typename Desc>
	bool     CommitDispatch(const Desc& desc, Packet& packet);
	bool     Usable(GuestRange range) const;
	bool     PrepareBuffers(const BufferBinding* buffers, uint32_t count);
	uint64_t CommitWrite(GuestRange range, uint64_t mapping_gen, Owner owner);
	void     SubmitAll(uint32_t reason);
	std::vector<OwnedPiece> OwnedPieces(GuestRange range) const;
	void                    Release(GuestRange range, uint64_t seq);
	bool                    WaitForWriter(uint64_t seq, GuestRange range, uint64_t mapping_gen);
	bool                    ReadScalar(GuestRange range, uint64_t seq, uint64_t mapping_gen);
	bool                    BringImages(GuestRange range, uint64_t mapping_gen);
	void                    PublishCopies();
	// Puts everything the GPU owns in the range into guest memory.
	bool BringBack(GuestRange range, uint64_t mapping_gen, ReadbackResult& result);

	mutable std::mutex     m_mutex;
	std::unique_ptr<Parts> m_parts;
	GpuV2Config            m_config;
	IntervalMap<Owner>     m_owned;
	uint64_t               m_next_op     = 1;
	uint64_t               m_backing_gen = 1;
	uint64_t               m_last_seq    = 0; // Of the GPU writes.
	GuestRange             m_images_at;       // Holds every image in m_owned, and more.
	bool                   m_deferred = false; // The readback manager has images for CopyDeferred().
	std::vector<uint64_t>  m_heap_images;      // Image ids by slot.

	// The labels that wait for the compute queue, in order. m_mutex comes before this one.
	std::mutex              m_label_mutex;
	std::condition_variable m_label_wake;
	std::deque<Label>       m_labels;
	bool                    m_label_stop = false;
	uint64_t                m_next_label = 1;
	std::thread             m_label_thread;
	uint64_t                m_labels_stored = 0;

	uint64_t m_frames             = 0;
	uint64_t m_draws              = 0;
	uint64_t m_dispatches         = 0;
	bool     m_in_frame           = false;
	uint64_t m_frame_begin_ns     = 0;
	uint64_t m_frame_begin_waited = 0;
	uint64_t m_first_frame_ns     = 0;
	uint64_t m_last_frame_ns      = 0;
	uint64_t m_stage_a_ns         = 0;
	uint64_t m_demand_reads       = 0;
	uint64_t m_waited_reads       = 0; // Of bytes the GPU owned.
	double   m_read_wait_us       = 0.0;
};

} // namespace Kyty::GpuV2
