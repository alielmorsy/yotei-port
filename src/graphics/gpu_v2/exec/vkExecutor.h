#pragma once

#include "graphics/gpu_v2/allocator/slabAllocator.h"
#include "graphics/gpu_v2/device/vkDevice.h"
#include "graphics/gpu_v2/exec/intervalMap.h"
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
	static constexpr uint64_t IMAGE_BYTES      = uint64_t {IMAGE_DIM} * IMAGE_DIM * 4;
	static constexpr uint32_t TARGET_WIDTH     = 1024; // Of the target of draws without a writable image.
	static constexpr uint32_t TARGET_HEIGHT    = 768;
	static constexpr uint32_t FRAME_SLOTS      = 3;
	static constexpr uint64_t BACKING_ALIGN    = 64ull << 10;
	static constexpr uint64_t STAGING_BYTES    = 4ull << 20; // Per frame slot, and once for readbacks.
	static constexpr uint32_t DRAW_IMAGES      = 4;          // Bindings 1..4.
	static constexpr uint32_t DISPATCH_IMAGE   = 2;          // The one image binding of a dispatch.
	static constexpr uint32_t PUSH_CONST_BYTES = 16;

	VkExecutor(VkDeviceContext& vk, SlabAllocator& slabs, GpuTimelineProfiler& timeline,
	           CpuStageSampler& sampler, CoherenceTracker& tracker, ReadbackManager& readbacks,
	           IGuestMemory& memory, PageGuard& guard)
	    : m_vk(vk), m_slabs(slabs), m_timeline(timeline), m_sampler(sampler), m_tracker(tracker),
	      m_readbacks(readbacks), m_memory(memory), m_guard(guard) {}
	~VkExecutor() { Shutdown(); }
	VkExecutor(const VkExecutor&)            = delete;
	VkExecutor& operator=(const VkExecutor&) = delete;

	bool Initialize(const GpuV2Config& config, std::string* err);
	void Shutdown();

	void BeginFrame(uint64_t frame_index);
	void EndFrame();
	bool Draw(const DrawPacket& packet);
	bool Dispatch(const DispatchPacket& packet);
	bool Upload(const UploadPacket& packet);
	bool WriteImage(const ImageWritePacket& packet);
	// Submits what is recorded.
	void Flush();

	// After Drain() only. They submit, wait for the writers of these bytes, and copy.
	bool ReadBuffer(GuestRange range, void* dst);
	bool ReadImage(uint64_t image_id, void* dst, uint64_t size);
	// Waits for the copy of an image that WriteImage started.
	void WaitCopiedImage(uint64_t writer_seq);
	// The memory is about to be unmapped, or was.
	void DropRange(GuestRange range, uint64_t next_op);

	// From any thread: guest memory is newer than the GPU's copy for every command from `next_op` on.
	void MarkCpuDirty(GuestRange range, uint64_t next_op);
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

	// After Drain() only.
	[[nodiscard]] PushStats GetPushStats() const;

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
		GuestRange     hazard; // Its place in the access maps, beyond all guest addresses.
	};
	// Waits until the GPU is done with it.
	struct Garbage {
		VkBuffer                buffer = VK_NULL_HANDLE;
		Image                   image;
		SlabAllocation          alloc;
		std::array<uint64_t, 2> ticks {};
	};
	struct Access {
		uint64_t tick  = 0;
		uint64_t epoch = 0;
	};
	struct AccessRequest {
		GuestRange range;
		bool       write = false;
	};
	struct FramePools {
		VkCommandPool                pool = VK_NULL_HANDLE;
		std::vector<VkCommandBuffer> buffers;
		size_t                       used = 0;
	};
	struct FrameSlot {
		std::array<FramePools, 2> pools;
		std::array<uint64_t, 2>   last_ticks {};
		VkBuffer                  staging = VK_NULL_HANDLE;
		SlabAllocation            staging_alloc;
		uint64_t                  staging_used = 0;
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
		VkPipeline                              pipelines[2] {};  // By BindPoint.
		Image*                                  target      = nullptr; // Of the open render pass.
		bool                                    span_open   = false;
		uint32_t                                span        = 0;
		uint64_t                                span_pass   = 0;
		uint64_t                                span_shader = 0;
		PushDescriptorTracker                   push {PushDescriptorMode::Incremental};
		std::vector<uint64_t>                   writers; // Guest writes in the open one.
		IntervalMap<Access>                     reads;
		IntervalMap<Access>                     writes;
	};
	struct PendingCopy {
		uint64_t     writer_seq = 0;
		GuestRange   range;
		uint64_t     tick   = 0; // Of the graphics queue.
		size_t       slot   = 0;
		VkDeviceSize offset = 0;
	};
	class StageTimer;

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
	void Barrier(Stream& stream);
	// Makes the stream open and safe for these accesses: waits for the other queue, or a barrier.
	bool Prepare(Stream& stream, std::span<const AccessRequest> requests);

	bool           EnsureBacking(GuestRange range);
	const Backing* FindBacking(GuestRange range) const;
	bool           UploadDirty(Stream& stream, GuestRange range, uint64_t op, bool* uploaded = nullptr);
	bool           Staging(uint64_t size, uint64_t alignment, VkDeviceSize& offset);
	Image*         FindOrMakeImage(Stream& stream, uint64_t image_id, uint64_t guest_address);
	bool           MakeImage(Stream& stream, uint32_t width, uint32_t height, uint32_t color, Image& out);
	void           Destroy(Garbage& garbage);
	void           CollectGarbage(bool all);
	void           CollectCopies();

	VkDescriptorBufferInfo BufferInfo(const BufferBinding* binding, uint32_t& extra_words) const;
	void PushSet(Stream& stream, BindPoint point, std::span<const VkDescriptorBufferInfo> buffers,
	             std::span<const VkDescriptorImageInfo> images);
	// Submits and waits, on a pool of its own.
	bool RunSync(QueueKind queue, uint64_t wait_gfx, uint64_t wait_compute,
	             const std::function<void(VkCommandBuffer)>& record);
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

	VkDescriptorSetLayout      m_set_layouts[2] {}; // By BindPoint, as the next two.
	VkPipelineLayout           m_layouts[2] {};
	VkPipeline                 m_pipelines[2] {};
	VkRenderPass               m_render_pass = VK_NULL_HANDLE;
	std::array<VkSampler, 4>   m_samplers {};
	std::array<Stream, 2>      m_streams;
	std::array<FrameSlot, FRAME_SLOTS> m_slots;
	size_t                     m_slot = 0;
	std::array<uint64_t, 2>    m_forgotten {}; // Up to these ticks the access maps are empty.

	std::array<VkCommandPool, 3>   m_sync_pools {}; // By QueueKind.
	std::array<VkCommandBuffer, 3> m_sync_cmds {};
	VkFence                        m_sync_fence = VK_NULL_HANDLE;

	VkBuffer       m_null_buffer = VK_NULL_HANDLE;
	SlabAllocation m_null_alloc;
	VkBuffer       m_readback_buffer = VK_NULL_HANDLE;
	SlabAllocation m_readback_alloc;
	VkBuffer       m_ring_buffer = VK_NULL_HANDLE;
	SlabAllocation m_ring_alloc;
	Image          m_default_image;
	Image          m_default_target;

	std::map<uint64_t, Backing>         m_backings; // By base.
	std::unordered_map<uint64_t, Image> m_images;   // By image_id. Its elements never move.
	uint64_t                            m_next_hazard = 0;
	std::vector<Garbage>                m_garbage;
	std::vector<PendingCopy>            m_copies;

	std::mutex            m_dirty_mutex;
	IntervalMap<uint64_t> m_dirty; // Guest bytes newer than the backing, with the op that sees them first.

	std::mutex               m_copied_mutex;
	std::vector<CopiedImage> m_copied;

	// Reused, so that a command allocates nothing.
	std::vector<AccessRequest>         m_requests;
	std::vector<VkWriteDescriptorSet>  m_full_writes;
	std::vector<VkWriteDescriptorSet>  m_push_writes;
	std::vector<GuestRange>            m_pieces;
	std::vector<VkBufferCopy>          m_regions;

	std::atomic<uint64_t> m_async_dispatches {0};
	std::atomic<uint64_t> m_failed_ops {0};
};

} // namespace Kyty::GpuV2
