#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPLOADJOBS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPLOADJOBS_H_

#include "common/common.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stop_token>
#include <thread>
#include <vector>

namespace Libs::Graphics {

class PageManager;

// Who copies the guest bytes of uploads into staging memory. KYTY_UPLOAD_JOBS=0: the GPU thread, 1
// (default): other threads, 2: they do, and what the staging memory holds at the submission is compared
// with a read made at the request. Not constant for the tests.
inline int g_upload_jobs = [] {
	const char* value = std::getenv("KYTY_UPLOAD_JOBS");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Copies of guest memory that other threads make. One thread asks for them. Each has to be done before
// the submission that reads the bytes, which FinishForSubmit sees to, and before the guest is told that
// it may rewrite them, which Drain sees to. Both run what nobody has begun and wait only for the rest.
// A guest store while one is pending faults as after a copy made at once: the page is dirty again and
// uploaded anew, and whichever bytes the late copy saw, the GPU could have read them too, as no signal
// lay between. With pages whose closes to stores were left (PageManager::FinishStoreCloses), whoever makes a copy
// closes its pages first, so Drain and FinishForSubmit see to the closes too.
class UploadJobs {
public:
	// Smaller batches are copied at once: the GPU thread copies about 12 MB/ms (the BDA syncs of Ghost
	// of Yotei), and waking sleeping threads costs about as much as these bytes, 5 us.
	static constexpr uint64_t MinBytes = 64 * 1024;

	// pages: whose pages the copies close. Null: of nobody.
	explicit UploadJobs(uint32_t threads, PageManager* pages = nullptr);
	// Makes what is left first.
	~UploadJobs();
	KYTY_CLASS_NO_COPY(UploadJobs);

	// A quarter of the cores (half the logical processors), as the GPU thread, the recording thread, the
	// draw runs, the read-ahead and the game run beside these.
	[[nodiscard]] static uint32_t Threads() noexcept;

	// The asking thread. The guest bytes must be backed, so that reading them cannot fault, and the
	// destination coherent host memory that lasts until a submission has passed the copy.
	void Copy(uint64_t address, uint8_t* destination, uint64_t size);
	// The asking thread, after the copies of a batch.
	void Publish();

	// The copies published so far, for FinishForSubmit.
	[[nodiscard]] uint64_t Requested() const noexcept {
		return m_published.load(std::memory_order_acquire);
	}
	// The GPU thread: afterwards every published copy is made.
	void Drain() noexcept {
		if (const auto upto = Requested(); m_finished.load(std::memory_order_acquire) < upto) [[unlikely]] {
			Finish(upto, true);
		}
	}
	// Right before a submission, on the thread that makes it.
	void FinishForSubmit(uint64_t upto, bool gpu_thread);

	// Tests: each thread of these calls it after it took a job and before it copies.
	static inline std::atomic<void (*)()> s_job_hook {nullptr};

private:
	static constexpr uint64_t Slots    = 1024;
	static constexpr uint32_t Pieces   = 16;
	static constexpr uint64_t JobBytes = 64 * 1024; // Larger batches are shared by several threads.

	struct Piece {
		uint64_t address;
		uint8_t* destination;
		uint64_t size;
	};
	struct alignas(64) Job {
		std::atomic<uint64_t>     done {0}; // Its number plus one, once its copies are made.
		uint32_t                  count = 0;
		uint64_t                  bytes = 0;
		std::array<Piece, Pieces> pieces {};
	};
	struct Expected {
		uint64_t             job;
		const uint8_t*       destination;
		std::vector<uint8_t> bytes;
	};

	void Make(uint64_t address, uint8_t* destination, uint64_t size);
	// Takes the next job below upto that nobody has, and makes its copies.
	bool RunOne(uint64_t upto, bool worker, bool gpu_thread);
	void Finish(uint64_t upto, bool gpu_thread) noexcept;
	void Work(const std::stop_token& stop);

	PageManager* const     m_pages;
	std::unique_ptr<Job[]> m_jobs;
	uint32_t               m_count = 0; // Pieces and bytes of the job being filled.
	uint64_t               m_bytes = 0;
	std::mutex             m_check_mutex;
	std::vector<Expected>  m_expected; // KYTY_UPLOAD_JOBS=2.

	alignas(64) std::atomic<uint64_t> m_published {0};
	alignas(64) std::atomic<uint64_t> m_claimed {0};
	alignas(64) std::atomic<uint64_t> m_finished {0}; // All jobs below it are done.
	alignas(64) std::atomic<uint32_t> m_wake {0};
	std::atomic<uint32_t>             m_sleeping {0};
	std::vector<std::jthread>         m_threads; // Last: they end before what they use.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPLOADJOBS_H_
