#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPLOADQUEUE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPLOADQUEUE_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/uploadRing.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler;
class UploadJobs;
struct GraphicContext;

// Large uploads cross PCIe on the transfer queue, into a ring on the card. The graphics queue then copies them
// from there, at the same place among its commands where it would have copied from staging memory. So the
// order between uploads and what reads or writes the bytes is that of UploadCopies, and only the graphics
// submission has to wait for the transfer. gpuBackend.uploadQueue: 0 off, 1 on, 2 also compares what the
// graphics queue finds in the ring with the staging memory.
class UploadQueue {
public:
	// A submission costs its thread about as much as copying smaller ones on the graphics queue saves.
	static constexpr uint64_t MinBytes = 256 * 1024;
	static constexpr uint64_t RingSize = 32 * 1024 * 1024;

	UploadQueue(GraphicContext& graphics, CommandScheduler& scheduler, UploadJobs* jobs, bool checks);
	// Everything that reads the ring is done.
	~UploadQueue();
	KYTY_CLASS_NO_COPY(UploadQueue);

	// GPU thread. Copies the staging bytes to the ring once the jobs published so far have written them, and
	// returns their offset there, for commands of the current tick. None if there is no room.
	[[nodiscard]] std::optional<uint64_t> Start(const Buffer& staging, uint64_t offset, uint64_t size);
	[[nodiscard]] const Buffer& Ring() const noexcept { return m_ring; }
	// With checks, after Start: the copy that has to be recorded beside those that read the ring, and where to.
	[[nodiscard]] std::optional<std::pair<vk::Buffer, vk::BufferCopy>> TakeCheck();

	// GPU thread: the last transfer started, for the submission that reads what it wrote.
	[[nodiscard]] uint64_t Started() const noexcept { return m_added.load(std::memory_order_relaxed); }
	// The thread that makes that submission: waits until the transfer is submitted, and adds a wait for it on the
	// card. That wait also makes the bytes visible there, so it is needed if the transfer is done as well.
	void AddWait(uint64_t value, std::vector<vk::SemaphoreSubmitInfo>& waits);

	// Tests: how long the thread waits before each submission.
	static inline std::atomic<uint32_t> s_delay_us {0};

private:
	static constexpr uint64_t Slots = 16;

	struct Check {
		std::unique_ptr<Buffer> read;     // What the graphics queue found.
		std::vector<uint8_t>    expected; // The staging bytes when the transfer was submitted.
	};
	struct Transfer {
		vk::Buffer             source;
		const uint8_t*         mapped = nullptr;
		vk::BufferCopy         copy;
		uint64_t               jobs = 0;
		std::shared_ptr<Check> check;
	};

	[[nodiscard]] bool IsDone(uint64_t value);
	void               Submit(uint64_t value);
	void               Work(const std::stop_token& stop);

	GraphicContext&                      m_graphics;
	CommandScheduler&                    m_scheduler;
	UploadJobs*                          m_jobs;
	const bool                           m_checks;
	Buffer                               m_ring;
	UploadRing                           m_places {RingSize};
	std::shared_ptr<Check>               m_check; // Until TakeCheck.
	vk::BufferCopy                       m_check_copy;
	vk::Semaphore                        m_timeline = nullptr; // Signaled with the number of each transfer.
	vk::CommandPool                      m_pool     = nullptr;
	std::array<vk::CommandBuffer, Slots> m_commands {};
	std::array<Transfer, Slots>          m_transfers;
	std::atomic<uint64_t>                m_done {0}; // Known to be.
	alignas(64) std::atomic<uint64_t> m_added {0};
	alignas(64) std::atomic<uint64_t> m_made {0};
	alignas(64) std::jthread m_thread; // Last: it ends before what it uses.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPLOADQUEUE_H_
