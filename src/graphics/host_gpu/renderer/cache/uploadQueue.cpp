#include "graphics/host_gpu/renderer/cache/uploadQueue.h"

#include "common/assert.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/uploadJobs.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/perfDiag.h"

#include <chrono>
#include <cstring>
#include <utility>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

} // namespace

UploadQueue::UploadQueue(GraphicContext& graphics, CommandScheduler& scheduler, UploadJobs* jobs, bool checks)
    : m_graphics(graphics), m_scheduler(scheduler), m_jobs(jobs), m_checks(checks),
      m_ring(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
             vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst, RingSize),
      m_timeline(CreateTimeline(graphics.device)) {
	const vk::CommandPoolCreateInfo pool {.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
	                                      .queueFamilyIndex = graphics.transfer_queue_family};
	RequireVulkanSuccess(graphics.device.createCommandPool(&pool, nullptr, &m_pool), "create upload command pool");
	const vk::CommandBufferAllocateInfo buffers {.commandPool        = m_pool,
	                                             .level              = vk::CommandBufferLevel::ePrimary,
	                                             .commandBufferCount = static_cast<uint32_t>(Slots)};
	RequireVulkanSuccess(graphics.device.allocateCommandBuffers(&buffers, m_commands.data()),
	                     "allocate upload commands");
	m_thread = std::jthread([this](const std::stop_token& stop) { Work(stop); });
}

UploadQueue::~UploadQueue() {
	const auto added = Started();
	for (auto made = m_made.load(std::memory_order_acquire); made < added;
	     made      = m_made.load(std::memory_order_acquire)) {
		m_made.wait(made, std::memory_order_acquire);
	}
	m_thread.request_stop();
	m_added.store(added + 1u);
	m_added.notify_one();
	m_thread.join();
	const vk::SemaphoreWaitInfo wait {.semaphoreCount = 1, .pSemaphores = &m_timeline, .pValues = &added};
	RequireVulkanSuccess(m_graphics.device.waitSemaphores(&wait, UINT64_MAX), "wait for uploads");
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
	m_graphics.device.destroySemaphore(m_timeline, nullptr);
}

bool UploadQueue::IsDone(uint64_t value) {
	if (m_done.load(std::memory_order_acquire) >= value) {
		return true;
	}
	uint64_t now = 0;
	RequireVulkanSuccess(m_graphics.device.getSemaphoreCounterValue(m_timeline, &now), "look for finished uploads");
	auto known = m_done.load(std::memory_order_relaxed);
	while (known < now && !m_done.compare_exchange_weak(known, now, std::memory_order_acq_rel)) {
	}
	return now >= value;
}

std::optional<uint64_t> UploadQueue::Start(const Buffer& staging, uint64_t offset, uint64_t size) {
	auto&      stats = PerfDiag::GetStats();
	const auto value = Started() + 1u;
	std::optional<uint64_t> place;
	if (value <= Slots || IsDone(value - Slots)) {
		place = m_places.Take(size, m_scheduler.CurrentTick(),
		                      [this](uint64_t tick) { return m_scheduler.IsFree(tick); });
	}
	if (!place) [[unlikely]] {
		stats.upload_queue_full.fetch_add(1, std::memory_order_relaxed);
		return std::nullopt;
	}
	auto& transfer  = m_transfers[value % Slots];
	transfer        = {.source = staging.Handle(), .copy = {offset, *place, size}};
	transfer.jobs   = m_jobs != nullptr ? m_jobs->Requested() : 0u;
	if (m_checks) [[unlikely]] {
		m_check       = std::make_shared<Check>();
		m_check->read = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
		                                         vk::BufferUsageFlagBits::eTransferDst, size);
		m_check_copy    = {*place, 0, size};
		transfer.mapped = staging.Mapped().data() + offset;
		transfer.check  = m_check;
	}
	m_added.store(value, std::memory_order_release);
	m_added.notify_one();
	stats.upload_queue_packages.fetch_add(1, std::memory_order_relaxed);
	stats.upload_queue_bytes.fetch_add(size, std::memory_order_relaxed);
	return place;
}

std::optional<std::pair<vk::Buffer, vk::BufferCopy>> UploadQueue::TakeCheck() {
	auto check = std::exchange(m_check, nullptr);
	if (check == nullptr) [[likely]] {
		return std::nullopt;
	}
	const auto target = check->read->Handle();
	m_scheduler.DeferOperation([check = std::move(check)] {
		auto& stats = PerfDiag::GetStats();
		check->read->Invalidate(0, check->read->Size());
		stats.upload_queue_checked.fetch_add(1, std::memory_order_relaxed);
		if (std::memcmp(check->read->Mapped().data(), check->expected.data(), check->expected.size()) != 0) {
			stats.upload_queue_wrong.fetch_add(1, std::memory_order_relaxed);
		}
	});
	return std::pair {target, m_check_copy};
}

void UploadQueue::AddWait(uint64_t value, std::vector<vk::SemaphoreSubmitInfo>& waits) {
	// A queue that waits for a value nobody has submitted yet is valid, but froze RTX 50 cards elsewhere.
	for (int i = 0; i < 256 && m_made.load(std::memory_order_acquire) < value; ++i) {
		Pause();
	}
	for (auto made = m_made.load(std::memory_order_acquire); made < value;
	     made      = m_made.load(std::memory_order_acquire)) {
		m_made.wait(made, std::memory_order_acquire);
	}
	auto& stats = PerfDiag::GetStats();
	(IsDone(value) ? stats.upload_queue_passed : stats.upload_queue_waited).fetch_add(1, std::memory_order_relaxed);
	waits.push_back({.semaphore = m_timeline, .value = value, .stageMask = vk::PipelineStageFlagBits2::eAllTransfer});
}

void UploadQueue::Submit(uint64_t value) {
	auto& transfer = m_transfers[value % Slots];
	if (m_jobs != nullptr) {
		m_jobs->FinishForSubmit(transfer.jobs, false);
	}
	if (transfer.check != nullptr) [[unlikely]] {
		transfer.check->expected.assign(transfer.mapped, transfer.mapped + transfer.copy.size);
		transfer.check.reset();
	}
	const auto                       command = m_commands[value % Slots];
	const vk::CommandBufferBeginInfo begin {.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
	RequireVulkanSuccess(command.begin(&begin), "begin upload commands");
	command.copyBuffer(transfer.source, m_ring.Handle(), 1, &transfer.copy);
	RequireVulkanSuccess(command.end(), "end upload commands");
	const vk::CommandBufferSubmitInfo commands {.commandBuffer = command};
	const vk::SemaphoreSubmitInfo     signal {
	        .semaphore = m_timeline, .value = value, .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
	const vk::SubmitInfo2 submit {.commandBufferInfoCount   = 1,
	                              .pCommandBufferInfos      = &commands,
	                              .signalSemaphoreInfoCount = 1,
	                              .pSignalSemaphoreInfos    = &signal};
	// Not behind readbacks that wait for the graphics queue, if there is a second queue.
	const bool        ready = m_graphics.ready_transfer_queue != nullptr;
	Common::LockGuard lock(ready ? m_graphics.ready_transfer_queue_mutex : m_graphics.transfer_queue_mutex);
	RequireVulkanSuccess((ready ? m_graphics.ready_transfer_queue : m_graphics.transfer_queue).submit2(1, &submit, nullptr),
	                     "submit upload");
}

void UploadQueue::Work(const std::stop_token& stop) {
	KYTY_PROFILER_THREAD("Thread_UploadQueue");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// A graphics submission can wait for it.
	(void)Common::Thread::SetCurrentPriorityHighest();
#endif
	for (uint64_t made = 0;;) {
		m_added.wait(made, std::memory_order_acquire);
		if (stop.stop_requested()) {
			return;
		}
		if (const auto delay = s_delay_us.load(std::memory_order_relaxed); delay != 0) [[unlikely]] {
			std::this_thread::sleep_for(std::chrono::microseconds(delay));
		}
		Submit(++made);
		m_made.store(made, std::memory_order_release);
		m_made.notify_all();
	}
}

} // namespace Libs::Graphics
