#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/config.h"
#include "common/threads.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/blockMover.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/samplerCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/memoryMap.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/queryResults.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "kernel/eventQueue.h"

#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
#include "graphics/gpu_v2/adapter/gpuV2Adapter.h"
#endif

#include <array>
#include <chrono>
#include <memory>
#include <shared_mutex>
#include <stop_token>
#include <vector>

namespace Libs::VideoOut {
class VideoOutDriver;
}

namespace Libs::Graphics {

class DrawRuns;
class GuestGpu;
struct RenderContextTestAccess;

#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
// Times the CPU stages of one in N draws and dispatches: each Lap counts the time since the one before for
// its stage. The sums of one operation are one sample each, recorded at its end however it ends.
class V2StageLaps {
public:
	V2StageLaps(Kyty::GpuV2::GpuV2Adapter* adapter, uint64_t op)
	    : m_adapter(adapter != nullptr && adapter->ShouldSampleCpu(op) ? adapter : nullptr) {
		if (m_adapter != nullptr) [[unlikely]] {
			m_since = std::chrono::steady_clock::now();
		}
	}
	~V2StageLaps() {
		if (m_adapter != nullptr) [[unlikely]] {
			for (uint32_t stage = 0; stage < m_ns.size(); stage++) {
				if (m_ns[stage] != 0) {
					m_adapter->RecordCpuStageNs(stage, m_ns[stage]);
				}
			}
		}
	}
	KYTY_CLASS_NO_COPY(V2StageLaps);
	// stage: see GpuV2Adapter::RecordCpuStageNs.
	void Lap(uint32_t stage) {
		if (m_adapter != nullptr) [[unlikely]] {
			const auto now = std::chrono::steady_clock::now();
			m_ns[stage] += static_cast<uint64_t>(std::chrono::nanoseconds(now - m_since).count());
			m_since = now;
		}
	}
	// Leaves out the time since the last Lap.
	void Skip() {
		if (m_adapter != nullptr) [[unlikely]] {
			m_since = std::chrono::steady_clock::now();
		}
	}

private:
	Kyty::GpuV2::GpuV2Adapter*            m_adapter;
	std::chrono::steady_clock::time_point m_since;
	std::array<uint64_t, 6>               m_ns {};
};
#endif

class EarlyResults;
class OldResults;
class ShaderReplace;

class RenderContext {
public:
	explicit RenderContext(GraphicContext&              graphics,
	                       const std::filesystem::path& shader_store = ShaderStorePath(),
	                       bool                         run_warmup   = true,
	                       const std::filesystem::path& shader_list  = {});
	~RenderContext();
	KYTY_CLASS_NO_COPY(RenderContext);

	void                                    WarmUpShaders(std::stop_token stop = {});

	[[nodiscard]] GraphicContext&           GetGraphics() const noexcept { return m_graphics; }
	void                                    InitializeGpu(VideoOut::VideoOutDriver* video_out);
	void                                    ShutdownGpu();
	[[nodiscard]] GuestGpu&                 GetGpu() const;
	// Runs a signal of the GPU on its thread, or here if there is none.
	void SendToGpu(Common::UniqueFunction<void>&& command);
	[[nodiscard]] VideoOut::VideoOutDriver& GetVideoOut() const;

	Common::Mutex&      GetMutex() { return m_mutex; }
	CommandScheduler&   GetCommandScheduler() { return m_command_scheduler; }
	PipelineCache&      GetPipelineCache() { return m_pipeline_cache; }
	DescriptorHeap&     GetDescriptorHeap() { return m_descriptor_heap; }
	ImageHeap&          GetImageHeap() { return m_image_heap; }
	SamplerCache&       GetSamplerCache() { return m_sampler_cache; }
	BufferCache&        GetBufferCache() { return m_buffer_cache; }
	TextureCache&       GetTextureCache() { return m_texture_cache; }
	const PageManager&  GetPageManager() const { return m_page_manager; }
	PageManager&        GetPageManager() { return m_page_manager; }
	ResolveCache&       GetResolveCache() { return m_resolve_cache; }
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	BlockMover&         GetBlockMover() { return m_block_mover; }
#endif
	RenderExecutor&     GetRenderExecutor() { return m_render_executor; }
	[[nodiscard]] EarlyResults* GetEarlyResults() const noexcept { return m_early_results.get(); }
	[[nodiscard]] OldResults*   GetOldResults() const noexcept { return m_old_results.get(); }
	[[nodiscard]] ShaderReplace* GetShaderReplace() const noexcept { return m_shader_replace.get(); }
	// Null without threads for it, or when nothing reads the tables ahead.
	DrawRuns*           GetDrawRuns() const { return m_draw_runs.get(); }
	OcclusionQueries&   GetOcclusionQueries() { return m_occlusion_queries; }
	// If enabled, it answers all queries and GetOcclusionQueries gets none.
	QueryResults&       GetQueryResults() { return m_query_results; }
	// Whether a guest query counts the samples of a draw.
	[[nodiscard]] bool  QueryOpen() const { return m_query_results.Open() || m_occlusion_queries.Open(); }
	// GPU thread, before the guest can see that the card ran the dumps of queries.
	void                PublishQueries() {
		const PerfDiag::ScopedWaitReason scope(PerfDiag::WaitReason::OcclusionQuery);
		m_occlusion_queries.Publish();
	}
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	// Null if it could not start, and after its shutdown.
	[[nodiscard]] Kyty::GpuV2::GpuV2Adapter* GetV2Adapter() const noexcept { return m_v2_adapter.get(); }
#endif
	RayTracing*         GetRayTracing() { return m_ray_tracing.get(); } // With ray queries only.

	[[nodiscard]] bool HandleFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept;
	// Whether the store at pc that faulted here can go ahead without the GPU-written bytes on its
	// page.
	[[nodiscard]] bool CanStoreInPlace(uint64_t pc, uint64_t fault_vaddr) noexcept;
	// For a store at pc that has not faulted yet but will: does what its fault would do, without the exception. False
	// if the fault would leave the page closed. Any thread of the game, outside the emulator's own code.
	[[nodiscard]] bool OpenForStore(uint64_t pc, uint64_t vaddr) noexcept;
	// Performs such a store. False, with nothing stored, if the fault must be handled instead.
	[[nodiscard]] bool StoreInPlace(uint64_t vaddr, const void* data, uint64_t size) noexcept;
	// Direct host-mediated writes (LibC memcpy/memmove/memset and Agc packet builders) through
	// the writable backing alias. Returns bytes completed from vaddr (0 = fall back to plain store).
	[[nodiscard]] size_t TryStoreGuest(uint64_t vaddr, const void* data, uint64_t size,
	                                   LibKernel::Memory::GuestWriteSource source) noexcept;
	[[nodiscard]] size_t TryFillGuest(uint64_t vaddr, uint8_t value, uint64_t size,
	                                  LibKernel::Memory::GuestWriteSource source) noexcept;
	// Whether a load at pc that faulted here can read clean bytes beside GPU-written ones.
	[[nodiscard]] bool CanLoadInPlace(uint64_t pc, uint64_t fault_vaddr) noexcept;
	// Performs such a load. False if the fault must be handled instead.
	[[nodiscard]] bool LoadInPlace(uint64_t vaddr, void* data, uint64_t size) noexcept;
	// For a loop that faulted at vaddr and still stores up to `end`: opens the closed pages ahead of
	// it in one go, or lowers `end` to what is better stored in place, or does nothing.
	// KYTY_COPY_LOOPS=0 turns it off.
	[[nodiscard]] Libs::LibKernel::Memory::LoopStore PrepareLoopStore(uint64_t vaddr,
	                                                                  uint64_t& end) noexcept;
	// Whether faults of a store that never gets through its page are found and the store made past
	// the protection. KYTY_REPEATED_FAULTS=0 turns it off.
	[[nodiscard]] static bool FindsRepeatedFaults() noexcept;
	[[nodiscard]] bool InvalidateMemory(uint64_t vaddr, uint64_t size);
	// Whether StoreOwn and CloseWrittenPages do more than a plain store and nothing.
	// KYTY_CLOSE_PAGES=0 turns them off.
	bool               closes_pages_ahead = ClosesPagesAhead();
	// GPU thread: stores 4 or 8 aligned bytes of its own to guest memory, in one access. Unlike a
	// plain store it neither faults on a page the caches closed nor opens it.
	void               StoreOwn(uint64_t vaddr, const void* data, uint64_t size);
	// Closes the pages the guest wrote, when it submits work. Others wait for locks held here, so
	// not at low priority.
	void               CloseWrittenPages();
	[[nodiscard]] bool IsMapped(uint64_t vaddr, uint64_t size) const noexcept;
	// Raised after each change of what IsMapped answers.
	[[nodiscard]] uint64_t MapChanges() const noexcept { return m_map_changes.load(std::memory_order_acquire); }
	void               MapMemory(uint64_t vaddr, uint64_t size);
	void               UnmapMemory(uint64_t vaddr, uint64_t size);
	void               PrepareBda();
	// At the guest's frame boundary, before the frame's last submission.
	void               EndFrame();
	// After it: counts and prints the statistics.
	void               FinishFrame();
	// Once per frame, between two lists: ages the caches and lets old resources go.
	void               Evict();
	void               RunGarbageCollector() {
		EndFrame();
		Evict();
		FinishFrame();
	}
	void               PrintTrims() const {
		if (m_memory_map) {
			m_memory_map->PrintTrims();
		}
	}

	void AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id);
	void DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id);
	void TriggerInterrupt(int event_id, uint32_t context_id);

private:
	static bool ClosesPagesAhead();

	struct InterruptEqRegistration {
		LibKernel::EventQueue::KernelEqueue eq       = LibKernel::EventQueue::KERNEL_EQUEUE_INVALID;
		int                                 event_id = 0;
	};

	// Waits for the image write-backs over the range's pages; returns whether any overlapped. For a
	// store of another thread also for downloads of images that go, which close no page.
	bool   WaitWriteBacks(uint64_t vaddr, uint64_t size, bool store = false);
	size_t TryDirectGuestWrite(uint64_t vaddr, const void* data, uint8_t fill_byte, bool is_fill,
	                           uint64_t size, LibKernel::Memory::GuestWriteSource source) noexcept;
	template <size_t StageBytes> // At least the size, or a page.
	size_t DirectGuestWrite(uint64_t vaddr, const void* data, uint8_t fill_byte, bool is_fill,
	                        uint64_t size, LibKernel::Memory::GuestWriteSource source) noexcept;

	GraphicContext&           m_graphics;
	Common::Mutex             m_mutex;
	RenderExecutor            m_render_executor;
	CommandScheduler          m_command_scheduler;
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	// Right after the scheduler: it asks for it, and members after this one may record.
	std::unique_ptr<Kyty::GpuV2::GpuV2Adapter> m_v2_adapter;
#endif
	// Null without gpuBackend.earlyResults or a second compute queue. Made once the caches exist, which look here.
	std::unique_ptr<EarlyResults> m_early_results;
	std::unique_ptr<OldResults>   m_old_results; // Null without KYTY_OLD_RESULTS.
	std::unique_ptr<ShaderReplace> m_shader_replace; // Null without KYTY_SHADER_REPLACE.
	DescriptorHeap            m_descriptor_heap;
	SamplerCache              m_sampler_cache;
	PageManager               m_page_manager;
	BufferCache               m_buffer_cache;
	ResolveCache              m_resolve_cache;
	TextureCache              m_texture_cache;
	ImageHeap                 m_image_heap;
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	BlockMover                m_block_mover {*this};
#endif
	PipelineCache             m_pipeline_cache; // Warm-up needs the image heap's descriptor layout.
	OcclusionQueries          m_occlusion_queries;
	QueryResults              m_query_results;
	std::unique_ptr<DrawRuns> m_draw_runs; // While there is a GPU thread.
	mutable std::shared_mutex m_mapped_ranges_mutex;
	RangeSet                  m_mapped_ranges;
	std::atomic<uint64_t>     m_map_changes {0};
	std::unique_ptr<GuestGpu> m_gpu;
	VideoOut::VideoOutDriver* m_video_out = nullptr;
	bool                      m_fault_process_pending = false;

	std::unique_ptr<RayTracing> m_ray_tracing;

	Common::Mutex                        m_interrupt_mutex;
	std::vector<InterruptEqRegistration> m_interrupt_eqs;
	void (*m_before_store_hook)(uint64_t)        = nullptr; // Before the regions are locked.
	void (*m_after_backing_write_hook)(uint64_t) = nullptr; // Between the store and its mark.
	// Null without KYTY_MEMORY_MAP and with KYTY_TRIM_TEXTURES=0. Last, as its thread reads the caches.
	std::unique_ptr<MemoryMap> m_memory_map;

	friend struct RenderContextTestAccess;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_
