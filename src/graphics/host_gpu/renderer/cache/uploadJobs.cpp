#include "graphics/host_gpu/renderer/cache/uploadJobs.h"

#include "common/assert.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "kernel/memory.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

// Batches come in groups, a few us apart.
constexpr auto SpinTime = std::chrono::microseconds(30);

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

// Takes no lock and cannot fault for backed memory.
void Read(uint64_t address, uint8_t* destination, uint64_t size) {
	if (!LibKernel::Memory::CopySparseMemory(address, destination, size)) {
		EXIT("UploadJobs: failed to read guest memory at 0x%016" PRIx64 "\n", address);
	}
}

} // namespace

uint32_t UploadJobs::Threads() noexcept {
	return std::clamp(std::thread::hardware_concurrency() / 8u, 1u, 4u);
}

UploadJobs::UploadJobs(uint32_t threads, PageManager* pages)
    : m_pages(pages), m_jobs(std::make_unique<Job[]>(Slots)) {
	m_threads.reserve(threads);
	for (uint32_t i = 0; i < threads; ++i) {
		m_threads.emplace_back([this](const std::stop_token& stop) { Work(stop); });
	}
}

UploadJobs::~UploadJobs() {
	Publish();
	Drain();
	for (auto& thread: m_threads) {
		thread.request_stop();
	}
	m_wake.fetch_add(1);
	m_wake.notify_all();
}

void UploadJobs::Make(uint64_t address, uint8_t* destination, uint64_t size) {
	if (m_pages != nullptr) {
		m_pages->FinishStoreCloses(address, size); // Before the first byte is read: a later store has to trap.
	}
	Read(address, destination, size);
}

void UploadJobs::Copy(uint64_t address, uint8_t* destination, uint64_t size) {
	while (size != 0) {
		const auto index = m_published.load(std::memory_order_relaxed);
		auto&      job   = m_jobs[index % Slots];
		if (m_count == 0 && index >= Slots &&
		    job.done.load(std::memory_order_acquire) != index - Slots + 1u) [[unlikely]] {
			// The ring is full: copied here rather than waiting for room.
			Make(address, destination, size);
			auto& stats = PerfDiag::GetStats();
			stats.upload_inline.fetch_add(1, std::memory_order_relaxed);
			stats.upload_inline_bytes.fetch_add(size, std::memory_order_relaxed);
			return;
		}
		const auto part       = std::min(size, JobBytes - m_bytes);
		job.pieces[m_count++] = {address, destination, part};
		m_bytes += part;
		if (g_upload_jobs == 2) [[unlikely]] {
			Expected expected {index, destination, std::vector<uint8_t>(part)};
			Read(address, expected.bytes.data(), part);
			std::lock_guard lock(m_check_mutex);
			m_expected.push_back(std::move(expected));
		}
		address += part;
		destination += part;
		size -= part;
		if (m_count == Pieces || m_bytes == JobBytes) {
			Publish();
		}
	}
}

void UploadJobs::Publish() {
	if (m_count == 0) {
		return;
	}
	const auto index = m_published.load(std::memory_order_relaxed);
	auto&      job   = m_jobs[index % Slots];
	job.count        = std::exchange(m_count, 0);
	job.bytes        = std::exchange(m_bytes, 0);
	// Sequentially consistent, as are the sleeper's accesses: either it sees the job or this sees it.
	m_published.store(index + 1u);
	if (m_sleeping.load() != 0) {
		m_wake.fetch_add(1);
		m_wake.notify_all();
	}
}

bool UploadJobs::RunOne(uint64_t upto, bool worker, bool gpu_thread) {
	auto index = m_claimed.load(std::memory_order_relaxed);
	do {
		if (index >= std::min(upto, m_published.load(std::memory_order_acquire))) {
			return false;
		}
	} while (!m_claimed.compare_exchange_weak(index, index + 1u, std::memory_order_acq_rel,
	                                          std::memory_order_relaxed));
	if (const auto hook = s_job_hook.load(std::memory_order_relaxed); hook != nullptr && worker)
	    [[unlikely]] {
		hook();
	}
	auto& job = m_jobs[index % Slots];
	for (uint32_t i = 0; i < job.count; ++i) {
		Make(job.pieces[i].address, job.pieces[i].destination, job.pieces[i].size);
	}
#if defined(__x86_64__) || defined(_M_X64)
	_mm_sfence(); // The staging memory may be write-combined.
#endif
	const auto bytes = job.bytes;
	job.done.store(index + 1u, std::memory_order_release); // The slot may be filled anew from here on.
	auto& stats = PerfDiag::GetStats();
	(gpu_thread ? stats.upload_inline : stats.upload_jobs).fetch_add(1, std::memory_order_relaxed);
	(gpu_thread ? stats.upload_inline_bytes : stats.upload_job_bytes)
	    .fetch_add(bytes, std::memory_order_relaxed);
	return true;
}

void UploadJobs::Finish(uint64_t upto, bool gpu_thread) noexcept {
	auto from = m_finished.load(std::memory_order_acquire);
	if (from >= upto) {
		return;
	}
	while (RunOne(upto, false, gpu_thread)) {
	}
	auto& stats = PerfDiag::GetStats();
	for (auto index = from; index < upto; ++index) {
		const auto& done = m_jobs[index % Slots].done;
		if (done.load(std::memory_order_acquire) > index) [[likely]] {
			continue;
		}
		// Another thread is in the middle of it.
		const auto start = std::chrono::steady_clock::now();
		for (uint32_t spins = 0; done.load(std::memory_order_acquire) <= index; ++spins) {
			if (spins < 256u) {
				Pause();
			} else {
				std::this_thread::yield();
			}
		}
		const auto waited = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                              std::chrono::steady_clock::now() - start)
		                                              .count());
		(gpu_thread ? stats.upload_gpu_waits : stats.upload_recorder_waits)
		    .fetch_add(1, std::memory_order_relaxed);
		(gpu_thread ? stats.upload_gpu_wait_ns : stats.upload_recorder_wait_ns)
		    .fetch_add(waited, std::memory_order_relaxed);
	}
	while (from < upto && !m_finished.compare_exchange_weak(from, upto, std::memory_order_acq_rel,
	                                                        std::memory_order_acquire)) {
	}
}

void UploadJobs::FinishForSubmit(uint64_t upto, bool gpu_thread) {
	Finish(upto, gpu_thread);
	if (g_upload_jobs != 2) [[likely]] {
		return;
	}
	std::lock_guard lock(m_check_mutex);
	std::erase_if(m_expected, [&](const Expected& expected) {
		if (expected.job >= upto) {
			return false;
		}
		if (std::memcmp(expected.destination, expected.bytes.data(), expected.bytes.size()) != 0) {
			PerfDiag::GetStats().upload_wrong.fetch_add(1, std::memory_order_relaxed);
		}
		return true;
	});
}

void UploadJobs::Work(const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_Uploads");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// The GPU thread or the recording thread may wait for a job begun here.
	(void)Common::Thread::SetCurrentPriorityHighest();
#endif
	auto idle = std::chrono::steady_clock::now();
	while (!stop.stop_requested()) {
		if (RunOne(UINT64_MAX, true, false)) {
			idle = std::chrono::steady_clock::now();
			continue;
		}
		if (std::chrono::steady_clock::now() - idle < SpinTime) {
			for (int i = 0; i < 16; ++i) Pause();
			continue;
		}
		const auto wake = m_wake.load();
		m_sleeping.fetch_add(1);
		if (m_claimed.load() >= m_published.load() && !stop.stop_requested()) {
			m_wake.wait(wake);
		}
		m_sleeping.fetch_sub(1);
		idle = std::chrono::steady_clock::now();
	}
}

} // namespace Libs::Graphics
