#pragma once

#include "graphics/gpu_v2/allocator/slabAllocator.h"
#include "graphics/gpu_v2/allocator/uploadRing.h"
#include "graphics/gpu_v2/device/vkDevice.h"
#include "graphics/gpu_v2/exec/accessLog.h"
#include "graphics/gpu_v2/exec/dirtyMap.h"
#include "graphics/gpu_v2/exec/pageGuard.h"
#include "graphics/gpu_v2/exec/pushDescriptorTracker.h"
#include "graphics/gpu_v2/memory/coherenceTracker.h"
#include "graphics/gpu_v2/memory/readbackManager.h"
#include "graphics/gpu_v2/public/config.h"
#include "graphics/gpu_v2/public/guestMemory.h"
#include "graphics/gpu_v2/public/types.h"
#include "graphics/gpu_v2/telemetry/gpuTimeline.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Kyty::GpuV2 {

// What Stage A sends through the pipe. `op` counts the commands in guest order.
struct DrawPacket {
	DrawDesc desc;
	uint64_t op = 0;
};
struct DispatchPacket {
	DispatchDesc desc;
	uint64_t     op          = 0;
	uint64_t     writer_seq  = 0; // Of binding 0.
	uint64_t     mapping_gen = 0; // Likewise.
};
struct DrawIndirectPacket {
	IndirectDrawDesc desc;
	uint64_t         op = 0;
};
struct DispatchIndirectPacket {
	IndirectDispatchDesc desc;
	uint64_t             op          = 0;
	uint64_t             writer_seq  = 0; // As in DispatchPacket.
	uint64_t             mapping_gen = 0;
};
struct UploadPacket {
	GuestRange range;
	uint64_t   op = 0;
};
struct ImageWritePacket {
	uint64_t   image_id   = 0;
	GuestRange range;
	uint64_t   writer_seq = 0;
	bool       copy_back  = false; // Copy it to host memory now, as the CPU is known to read it.
};
struct HeapSlotPacket {
	uint32_t slot          = 0;
	uint64_t image_id      = 0;
	uint64_t guest_address = 0;
};
struct LabelPacket {
	uint64_t id = 0;
};
// The bytes from the first to the last VkDrawIndirectCommand.
inline GuestRange IndirectDrawArguments(const IndirectDrawDesc& desc) {
	return {desc.args_addr, uint64_t {desc.draw_count - 1} * desc.stride + sizeof(VkDrawIndirectCommand)};
}

// What a PacketKind::Custom is, in PacketHeader::flags.
enum class CustomPacket : uint16_t { ImageWrite, HeapSlot, DrawIndirect, DispatchIndirect, Label };
static_assert(std::is_trivially_copyable_v<DrawPacket> && std::is_trivially_copyable_v<DispatchPacket>);

// An image that was copied back ahead of the read.
struct CopiedImage {
	uint64_t             writer_seq = 0;
	GuestRange           range;
	std::vector<uint8_t> bytes;
};

// Stage B: records and submits. Everything here belongs to the consumer thread of the pipe, or to Stage A
// after a Drain(), except the methods that say otherwise.
class VkExecutor final {
public:
	static constexpr uint32_t IMAGE_DIM        = 64; // Every image is a square of RGBA8 texels.
	static constexpr uint64_t TEXEL_BYTES      = 4;
	static constexpr uint64_t IMAGE_BYTES      = uint64_t {IMAGE_DIM} * IMAGE_DIM * TEXEL_BYTES;
	static constexpr uint32_t TARGET_WIDTH     = 1024; // Of the target of draws without a writable image.
	static constexpr uint32_t TARGET_HEIGHT    = 768;
	static constexpr uint32_t FRAME_SLOTS      = 3;
	static constexpr uint64_t BACKING_ALIGN    = 64ull << 10;
	static constexpr uint64_t READBACK_BYTES   = 4ull << 20; // Per frame slot, and once for reads on demand.
	static constexpr uint32_t DRAW_IMAGES      = 4;          // Bindings 1..4.
	static constexpr uint32_t DISPATCH_IMAGE   = 2;          // The one image binding of a dispatch.
	static constexpr uint32_t DRAW_CONST_BYTES = 16;         // The slots of the image heap follow them.
	static constexpr uint32_t ALL_CONST_BYTES  = 32;

	VkExecutor(VkDeviceContext& vk, SlabAllocator& slabs, GpuTimelineProfiler& timeline,
	           CpuStageSampler& sampler, CoherenceTracker& tracker, ReadbackManager& readbacks,
	           IGuestMemory& memory, PageGuard& guard)
	    : m_vk(vk), m_slabs(slabs), m_timeline(timeline), m_sampler(sampler), m_tracker(tracker),
	      m_readbacks(readbacks), m_memory(memory), m_guard(guard) {}
	~VkExecutor() { Shutdown(); }
	VkExecutor(const VkExecutor&)            = delete;
	VkExecutor& operator=(const VkExecutor&) = delete;

	// `static_heap` is for tests: as if the driver had no descriptor indexing.
	bool Initialize(const GpuV2Config& config, bool static_heap, std::string* err);
	void Shutdown();

	void BeginFrame(uint64_t frame_index);
	void EndFrame();
	bool Draw(const DrawPacket& packet);
	bool Dispatch(const DispatchPacket& packet);
	bool DrawIndirect(const DrawIndirectPacket& packet);
	bool DispatchIndirect(const DispatchIndirectPacket& packet);
	bool Upload(const UploadPacket& packet);
	bool WriteImage(const ImageWritePacket& packet);
	bool SetHeapSlot(const HeapSlotPacket& packet);
	// Submits the compute work recorded so far, and says when it is done.
	std::pair<QueueKind, uint64_t> CloseCompute();
	// Submits what is recorded.
	void Flush();

	// After Drain() only, and one at a time. They submit what is recorded, and then a copy that comes after the
	// writers of these bytes. Neither waits for the GPU: that is up to FinishRead(), if they return true.
	bool StartReadBuffer(GuestRange range); // At most READBACK_BYTES.
	bool StartReadImage(uint64_t image_id, uint64_t size);
	// From any thread, also while the consumer records: waits for the copy, and takes its bytes.
	bool FinishRead(void* dst, uint64_t size);
	// After Drain() only. Submits the copy of an image that WriteImage recorded, and returns its tick of the
	// graphics queue. 0 if there is none left to wait for.
	uint64_t SubmitCopiedImage(uint64_t writer_seq);
	// After Drain() only: hands the copies that are done to TakeCopiedImages().
	void CollectCopies();
	// After Drain() only, and not between StartRead..() and FinishRead(). The memory is about to be unmapped,
	// or was. Empties the heap slots of the images there, and returns them.
	std::vector<uint32_t> DropRange(GuestRange range, uint64_t next_op);

	// From any thread: guest memory is newer than the GPU's copy for every command from `next_op` on.
	void MarkCpuDirty(GuestRange range, uint64_t next_op) { m_dirty.Mark(range, next_op); }
	// Likewise for the part of a linear image that lies in the range.
	void MarkImageDirty(uint64_t image_id, GuestRange range, uint64_t next_op);
	// From any thread.
	std::vector<CopiedImage> TakeCopiedImages();
	// From any thread: makes what the GPU wrote to the scalar ring visible.
	void InvalidateRing(uint64_t offset, uint64_t size) const {
		m_slabs.InvalidateHostRange(m_ring_alloc, offset, size);
	}
	// From any thread: tells the tracker which ticks are done.
	void     Poll();
	uint64_t AsyncDispatches() const { return m_async_dispatches.load(std::memory_order_relaxed); }
	uint64_t FailedOps() const { return m_failed_ops.load(std::memory_order_relaxed); }
	// How long BeginFrame() waited for the GPU to finish an older frame.
	uint64_t GpuWaitNs() const { return m_gpu_wait_ns.load(std::memory_order_relaxed); }
	// These two are fixed by Initialize().
	uint32_t HeapSlots() const { return m_heap_slot_count; }
	bool     UsesDescriptorPools() const { return m_use_pools; }

	// After Drain() only.
	[[nodiscard]] PushStats GetPushStats() const;
	struct Counts {
		uint64_t pool_binds          = 0;
		uint64_t heap_draws          = 0;
		uint64_t indirect_draws      = 0;
		uint64_t indirect_dispatches = 0;
		uint64_t upload_bytes        = 0;
		uint64_t upload_waits        = 0;
	};
	[[nodiscard]] Counts GetCounts() const;

private:
	struct Backing {
		uint64_t       base   = 0;
		uint64_t       size   = 0;
		VkBuffer       buffer = VK_NULL_HANDLE;
		SlabAllocation alloc;
	};
	struct Image {
		VkImage        image       = VK_NULL_HANDLE;
		VkImageView    view        = VK_NULL_HANDLE;
		VkFramebuffer  framebuffer = VK_NULL_HANDLE; // Made for the first draw to it.
		SlabAllocation alloc;
		uint32_t       width         = 0;
		uint32_t       height        = 0;
		uint64_t       guest_address = 0;
		GuestRange     linear; // Its bytes in guest memory, once WriteImage() told them.

		std::array<Access, 2> reads; // By queue.
		std::array<Access, 2> writes;
	};
	// Waits until the GPU is done with it.
	struct Garbage {
		VkBuffer                buffer = VK_NULL_HANDLE;
		Image                   image;
		SlabAllocation          alloc;
		std::array<uint64_t, 2> ticks {};
	};
	struct AccessRequest {
		GuestRange range; // Of buffers, without an image.
		Image*     image    = nullptr;
		bool       write    = false;
		bool       indirect = false; // Read as the arguments of a command.
	};
	struct FramePools {
		VkCommandPool                pool = VK_NULL_HANDLE;
		std::vector<VkCommandBuffer> buffers;
		size_t                       used = 0;
	};
	// Sets of one layout. They are written again when their frame slot comes round, which costs less than to
	// reset the pools and allocate them anew.
	struct SetPool {
		std::vector<VkDescriptorPool> pools;
		std::vector<VkDescriptorSet>  sets;
		size_t                        used = 0;
	};
	// A copy of the image heap.
	struct HeapSet {
		VkDescriptorPool pool    = VK_NULL_HANDLE;
		VkDescriptorSet  set     = VK_NULL_HANDLE;
		uint64_t         version = 0; // Has the changes of m_heap up to this one.
	};
	struct HeapSlot {
		uint64_t image_id      = 0; // 0: empty, which samples the default image.
		uint64_t guest_address = 0;
		Image*   image         = nullptr;
		uint64_t version       = 1;
		uint64_t used_by       = 0; // The m_heap_serial of the last draw with it.
	};
	struct FrameSlot {
		std::array<FramePools, 2> pools;
		std::array<uint64_t, 2>   last_ticks {};
		VkBuffer                  copies = VK_NULL_HANDLE; // Of images, on their way to the guest.
		SlabAllocation            copies_alloc;
		uint64_t                  copies_used = 0;
		std::array<SetPool, 2>    sets; // By BindPoint.
		std::vector<HeapSet>      heap_sets;
		size_t                    heap_sets_used = 0;
		uint32_t                  args_used      = 0; // Of its part of m_args_buffer.
	};
	// A queue and the command buffer that is being recorded for it.
	struct Stream {
		QueueKind                               queue = QueueKind::Graphics;
		VkCommandBuffer                         cmd   = VK_NULL_HANDLE; // Null: none is open.
		bool                                    has_work    = false;
		uint64_t                                tick        = 0; // That the open one will signal.
		uint64_t                                wait_other  = 0; // For the open one.
		uint64_t                                waited      = 0; // Highest tick of the other queue waited for.
		uint64_t                                epoch       = 1; // Grows with every barrier.
		uint64_t                                args_epoch  = 1; // Of the last barrier for indirect arguments.
		uint64_t                                closed_epoch = 0; // Of the last submission.
		uint64_t                                settled     = 0; // Epochs of the other queue waited for.
		VkPipeline                              pipelines[2] {};  // By BindPoint.
		Image*                                  target      = nullptr; // Of the open render pass.
		bool                                    span_open   = false;
		uint32_t                                span        = 0;
		uint64_t                                span_pass   = 0;
		uint64_t                                span_shader = 0;
		PushDescriptorTracker                   push {PushDescriptorMode::Incremental};
		VkDescriptorSet                         heap = VK_NULL_HANDLE; // Bound as set 1.
		std::vector<uint64_t>                   writers; // Guest writes in the open one.
		AccessLog                               reads;   // Of buffers. An image has its own.
		AccessLog                               writes;
	};
	struct PendingCopy {
		uint64_t     writer_seq = 0;
		GuestRange   range;
		uint64_t     tick   = 0; // Of the graphics queue.
		size_t       slot   = 0;
		VkDeviceSize offset = 0;
	};
	class StageTimer;

	bool CreateLayouts(std::string* err);
	bool CreatePipelines(std::string* err);
	bool CreateFixedResources(const GpuV2Config& config, std::string* err);

	Stream& StreamOf(QueueKind queue) { return m_streams[static_cast<size_t>(queue)]; }
	Stream& Other(const Stream& stream) {
		return m_streams[stream.queue == QueueKind::Graphics ? 1 : 0];
	}
	bool Open(Stream& stream);
	bool Submit(Stream& stream);
	void EndPass(Stream& stream);
	bool BeginPass(Stream& stream, Image& target);
	void BeginSpan(Stream& stream, uint64_t pass_id, uint64_t shader_hash, const char* label);
	void Barrier(Stream& stream, bool for_arguments);
	// Makes the stream open and safe for these accesses: waits for the other queue, or a barrier.
	bool Prepare(Stream& stream, std::span<const AccessRequest> requests);

	bool           EnsureBacking(GuestRange range);
	const Backing* FindBacking(GuestRange range) const;
	void           ForgetBackings() { m_recent_backings.fill(nullptr); }
	// Makes the buffers of a command exist and hold what the guest stored before it. Empty ranges are left out.
	bool           ReadyBuffers(Stream& stream, std::span<const GuestRange> ranges, uint64_t op,
	                            std::span<const Backing*> out, bool& uploaded);
	bool           UploadDirty(Stream& stream, const Backing& backing, GuestRange range, uint64_t op,
	                           bool& uploaded);
	bool           UploadDirtyImage(Stream& stream, uint64_t image_id, Image& image, uint64_t op);
	// Copies guest memory to the upload ring. `record` has to record the copies of the slices so far: it is
	// called when they have to be submitted to make room.
	template <typename Record>
	bool           Stage(GuestRange part, UploadSlice& slice, Record&& record);
	uint64_t       LargestUpload() const;
	bool           CopySpace(uint64_t alignment, VkDeviceSize& offset);
	// Also uploads what the guest stored in it before `op`.
	Image*         FindOrMakeImage(Stream& stream, uint64_t image_id, uint64_t guest_address, uint64_t op);
	bool           MakeImage(Stream& stream, uint32_t width, uint32_t height, uint32_t color, Image& out);
	void           Destroy(Garbage& garbage);
	void           CollectGarbage(bool all);

	// Everything of a draw but the draw itself.
	template <typename Desc>
	bool PrepareDraw(Stream& stream, const Desc& desc, uint64_t op, std::span<const GuestRange> arguments,
	                 std::span<const Backing*> argument_backings, StageTimer& timer);
	// Everything of a dispatch: `record` makes the call.
	template <typename Packet, typename Record>
	bool RunDispatch(const Packet& packet, GuestRange arguments, bool convert, Record&& record);
	bool TakeArguments(uint32_t& index);
	void BindPipeline(Stream& stream, BindPoint point, VkPipeline pipeline);

	bool HeapImages(Stream& stream, const uint32_t* indices, uint64_t op,
	                std::array<Image*, HEAP_IMAGE_COUNT>& out);
	void ChangeHeapSlot(HeapSlot& slot, Image* image);
	bool BindHeap(Stream& stream);
	bool MakeHeapSet(HeapSet& out);

	VkDescriptorBufferInfo BufferInfo(const Backing* backing, uint64_t address, uint64_t size,
	                                  uint32_t& extra_words) const;
	VkDescriptorSet TakeSet(BindPoint point);
	bool PushSet(Stream& stream, BindPoint point, std::span<const VkDescriptorBufferInfo> buffers,
	             std::span<const VkDescriptorImageInfo> images);
	// Records into the one command buffer of a pool.
	bool RecordAlone(size_t pool, const std::function<void(VkCommandBuffer)>& record);
	bool Fail(const char* what);

	VkDeviceContext&     m_vk;
	SlabAllocator&       m_slabs;
	GpuTimelineProfiler& m_timeline;
	CpuStageSampler&     m_sampler;
	CoherenceTracker&    m_tracker;
	ReadbackManager&     m_readbacks;
	IGuestMemory&        m_memory;
	PageGuard&           m_guard;

	bool m_ready          = false;
	bool m_async          = false;
	bool m_profile_groups = false;
	bool m_use_pools      = false; // Instead of push descriptors.
	bool m_heap_late      = false; // The heap may change after it is bound.
	bool m_multi_draw     = false;

	VkDescriptorSetLayout      m_set_layouts[2] {}; // By BindPoint, as the next two.
	VkPipelineLayout           m_layouts[2] {};
	VkPipeline                 m_pipelines[2] {};
	VkPipeline                 m_heap_pipeline    = VK_NULL_HANDLE; // Graphics.
	VkPipeline                 m_convert_pipeline = VK_NULL_HANDLE; // Compute.
	VkDescriptorSetLayout      m_heap_layout      = VK_NULL_HANDLE;
	VkRenderPass               m_render_pass = VK_NULL_HANDLE;
	std::array<VkSampler, 4>   m_samplers {};
	std::array<Stream, 2>      m_streams;
	std::array<FrameSlot, FRAME_SLOTS> m_slots;
	size_t                     m_slot = 0;
	std::array<uint64_t, 2>    m_forgotten {}; // Up to these ticks the access maps are empty.

	// Each has one command buffer, as a read can be in flight while the consumer joins buffers.
	static constexpr std::array    ALONE_QUEUES {QueueKind::Graphics, QueueKind::Graphics, QueueKind::Transfer};
	static constexpr size_t        JOIN_POOL = 0, READ_IMAGE_POOL = 1, READ_BUFFER_POOL = 2;
	std::array<VkCommandPool, 3>   m_alone_pools {};
	std::array<VkCommandBuffer, 3> m_alone_cmds {};
	VkFence                        m_read_fence = VK_NULL_HANDLE; // Of the transfer queue.
	uint64_t                       m_read_tick  = 0; // Of the graphics queue. 0: the read is on the transfer queue.
	std::atomic<bool>              m_reading {false}; // No buffer may be destroyed meanwhile.

	VkBuffer       m_null_buffer = VK_NULL_HANDLE;
	SlabAllocation m_null_alloc;
	VkBuffer       m_readback_buffer = VK_NULL_HANDLE;
	SlabAllocation m_readback_alloc;
	VkBuffer       m_ring_buffer = VK_NULL_HANDLE;
	SlabAllocation m_ring_alloc;
	VkBuffer       m_args_buffer = VK_NULL_HANDLE; // Converted thread counts, a part for each frame slot.
	SlabAllocation m_args_alloc;
	UploadRing     m_uploads;
	Image          m_default_image;
	Image          m_default_target;

	std::map<uint64_t, Backing>         m_backings; // By base.
	std::unordered_map<uint64_t, Image> m_images;   // By image_id. Its elements never move.
	// In front of the two maps, whose elements stay where they are until they are erased.
	mutable std::array<const Backing*, 4>             m_recent_backings {};
	mutable size_t                                    m_next_recent = 0;
	std::array<std::pair<uint64_t, Image*>, 256>      m_recent_images {};
	std::vector<Garbage>                m_garbage;
	std::vector<PendingCopy>            m_copies;

	std::vector<HeapSlot> m_heap;
	uint32_t              m_heap_slot_count = 0;
	uint64_t              m_heap_version    = 1;
	uint64_t              m_heap_serial     = 0;       // Grows with every set taken.
	HeapSet*              m_heap_set        = nullptr; // Null: the next draw takes one.

	DirtyMap m_dirty; // Of buffers.

	std::mutex                                 m_dirty_images_mutex;
	std::unordered_map<uint64_t, DirtySpans>   m_dirty_images; // By image_id. None is empty.
	std::atomic<size_t>                        m_dirty_image_count {0};

	std::mutex               m_copied_mutex;
	std::vector<CopiedImage> m_copied;

	// Reused, so that a command allocates nothing.
	std::vector<AccessRequest>         m_requests;
	std::vector<VkWriteDescriptorSet>  m_full_writes;
	std::vector<VkWriteDescriptorSet>  m_push_writes;
	std::vector<GuestRange>            m_pieces;
	std::vector<VkBufferCopy>          m_regions;
	std::vector<VkBufferImageCopy>     m_image_regions;

	std::atomic<uint64_t> m_async_dispatches {0};
	std::atomic<uint64_t> m_failed_ops {0};
	std::atomic<uint64_t> m_gpu_wait_ns {0};
	Counts                m_counts; // Without those of the upload ring.
};

} // namespace Kyty::GpuV2
