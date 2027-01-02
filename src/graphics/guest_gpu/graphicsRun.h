#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/threads.h"
#include "common/uniqueFunction.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/frameChain.h"
#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <semaphore>
#include <span>
#include <thread>
#include <vector>

namespace Libs::Graphics {

class DrawPipe;
class EarlyTextures;
class RenderContext;

class GuestGpu final {
public:
	explicit GuestGpu(RenderContext& renderer);
	~GuestGpu();
	KYTY_CLASS_NO_COPY(GuestGpu);

	void               Shutdown();
	[[nodiscard]] bool IsStopping();
	void               SendCommand(Common::UniqueFunction<void>&& command);
	// The same for a signal that lists may wait for, also while the GPU shuts down.
	void               SendSignal(Common::UniqueFunction<void>&& command);
	void               SendCommandSync(Common::UniqueFunction<void>&& command);
	// Runs a readback request on the GPU thread and waits for it. A request can also run while the
	// GPU thread waits for a copy inside a packet; it then gets true, may use nothing the packet
	// can be in the middle of, and returns false to run again between packets.
	void               SendReadbackSync(std::function<bool(bool)>&& request);
	// GPU thread, inside a packet: runs the waiting readback requests that can run there.
	void               ProcessReadbacks();
	// Returns once a copy a queue is suspended for lands, a queue's label has its value or other work
	// arrives, at most after 1 ms.
	void               SpinForQueues();

	// Submitted command memory is borrowed and must remain valid until GPU execution completes.
	void Submit(std::span<const uint32_t> commands);
	void SubmitCompute(uint32_t queue, std::span<const uint32_t> commands);
	void SubmitFlipPreparation(uint64_t request_id);
	// Insert an ordered graphics drain; only a previous suspend point can block the caller.
	void SuspendPoint();
	// Wait for guest command processing, including all compute queues and the signals held back for them
	// (not native GPU completion).
	void              WaitForIdle();
	[[nodiscard]] int  GetFrameNum() const;
	[[nodiscard]] bool HasDrawPipe() const noexcept { return m_draw_pipe != nullptr; }
	void               PrintDrawPipe(std::FILE* out, double seconds, uint64_t frames);

	[[nodiscard]] static bool IsGpuThread() noexcept;

private:
	static constexpr uint32_t ComputePipeCount     = 7;
	static constexpr uint32_t QueuesPerComputePipe = 8;
	static constexpr uint32_t ComputeQueueCount    = ComputePipeCount * QueuesPerComputePipe;
	static constexpr uint32_t ComputeQueueBase     = 0x20;
	static constexpr uint32_t QueueCount           = 1 + ComputeQueueCount;

	enum class SubmissionType { Commands, FlipPreparation, SuspendPoint };

	struct Submission {
		SubmissionType            type     = SubmissionType::Commands;
		uint32_t                  queue_id = 0;
		std::span<const uint32_t> commands;
		Pm4Execution              execution;
		bool                      blocked         = false;
		// Diagnostics: since when nothing but its turn is missing, as far as that was seen.
		std::chrono::steady_clock::time_point ready_since {};
		FrameChain                            chain;
		// The store it is stopped before until dispatches on the card's compute queue are done, if any, and
		// whether that one goes ahead since another queue waits for it.
		GuestRange                stopped_store;
		bool                      store_released  = false;
		uint64_t                  flip_request_id = 0;
		uint64_t                  frame           = 0; // See Common::FrameLatency.
		std::shared_ptr<TableReadAhead::List> read_ahead; // Null when nothing reads it ahead.
		uint64_t                  release         = 0; // See BufferCache::NoteRelease.
	};

	struct ReadbackRequest {
		std::function<bool(bool)> run;
		bool                      done = false; // GPU thread only.
		std::binary_semaphore     finished {0};
	};
	static void       RunReadback(ReadbackRequest& request, bool inside_packet);
	// Before a guest thread is told anything: pages that are left open to stores for an upload get closed.
	void              FinishStoreCloses();

	// GPU thread, while all queues are stopped: stores the labels held for the card's compute queue if one
	// of the queues waits for such a label, or for the store another one is stopped before. Without such a
	// queue only the guest's threads could wait: they are told once the dispatches are really done, and the
	// graphics queue goes on beside those.
	bool              ReleaseHeldLabels();
	bool              ReleaseStoppedStore(uint64_t address, uint64_t size); // Under m_queue_mutex.
	// GPU thread, with nothing to run, under m_queue_mutex, which it leaves for a while. For
	// KYTY_ASYNC_ORDER_LABELS=2: stores all held labels, unless a list of the queue that made them is left,
	// which the guest may reuse once it has its label. One stopped before a store goes on with that instead.
	bool              ReleaseIdleLabels();
	void              WatchQueues() { // Under m_queue_mutex.
		m_watch_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
	}
	void              PushCommand(Common::UniqueFunction<void>&& command); // Under m_queue_mutex.
	void              Enqueue(Submission submission);
	void              ProcessCommands();
	bool              Process(Submission& submission);
	void              Evict(); // GPU thread, between lists. See m_evict_due.
	// Null if none waits. See EarlyTextures.
	[[nodiscard]] EarlyTextures* EarlyTexturesToMake() const;
	void                         MakeEarlyTexture();
	[[nodiscard]] bool HasPendingCommands() const noexcept {
		return m_pending_commands.load(std::memory_order_acquire) != 0;
	}
	static void       OnDrawPipeStart(void* data);
	static void       OnDrawPipeStop(void* data);
	static void       RunDrawPipePacket(void* data, const uint8_t* packet, uint32_t size);
	void              ExecuteDrawPipePacket(const uint8_t* packet, uint32_t size);
	static void       ThreadRun(void* data);
	CommandProcessor& GetProcessor(uint32_t queue_id);

	RenderContext&                                 m_renderer;
	Common::Mutex                                  m_queue_mutex;
	std::mutex                                     m_shutdown_mutex;
	Common::CondVar                                m_work_available;
	Common::CondVar                                m_idle;
	std::array<std::deque<Submission>, QueueCount> m_queues;
	std::deque<Common::UniqueFunction<void>>       m_commands;
	std::atomic_uint32_t                           m_pending_commands {0};
	std::vector<std::shared_ptr<ReadbackRequest>>  m_readbacks; // Not yet done; also in m_commands.
	uint32_t                                       m_next_queue        = 0;
	uint32_t                                       m_submission_count  = 0;
	// Until when a stop of all queues is watched instead of slept through: a while after the last
	// progress or new list.
	std::chrono::steady_clock::time_point          m_watch_until;
	bool                                           m_processing          = false;
	bool                                           m_accepting           = true;
	bool                                           m_stopping            = false;
	bool                                           m_shutdown_complete   = false;
	// Under m_queue_mutex: the caches are to be aged for the last frame. The GPU thread does it once it has no
	// list, or before the next time is due.
	bool                                           m_evict_due           = false;
	bool                                           m_pending_flush       = false;
	uint32_t                                       m_pending_flush_queue = 0;
	uint64_t                                       m_pending_flush_tick  = 0;
	std::binary_semaphore                          m_suspend_point_ready {1};

	std::unique_ptr<CommandProcessor>                                m_gfx_cp;
	std::array<std::unique_ptr<CommandProcessor>, ComputeQueueCount> m_compute_cp;

	// Stage A -> Stage B draw/dispatch pipeline (null when KYTY_DRAW_PIPE=0).
	std::unique_ptr<DrawPipe> m_draw_pipe;
	HW::Context               m_pipe_ctx;
	HW::UserConfig            m_pipe_ucfg;
	HW::Shader                m_pipe_sh;

	std::atomic_int m_done_num = 0;
	std::jthread    m_thread;

	friend class CommandProcessor;
};
} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_ */
