#include "graphics/presentation/window/reflex.h"

#include "common/emulatorConfig.h"
#include "common/frameLatency.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/upscaler/streamline.h"

#include <array>
#include <chrono>
#include <shared_mutex>

namespace Libs::Graphics::Reflex {
namespace {

using Common::FrameLatency::Mark;

// The driver holds the game back for less than one frame. If its signal never comes, the game goes on after this.
constexpr uint64_t SLEEP_LIMIT_NS = 100'000'000;
// The present thread rarely needs longer for one call. If it does, the frame is not held back.
constexpr std::chrono::milliseconds SWAPCHAIN_LIMIT {2};
constexpr uint32_t PRESENTS_PER_READ = 32; // The driver keeps the times of the last 64 frames.

static_assert(static_cast<int>(Mark::SimulationStart) == VK_LATENCY_MARKER_SIMULATION_START_NV &&
              static_cast<int>(Mark::RenderSubmitEnd) == VK_LATENCY_MARKER_RENDERSUBMIT_END_NV &&
              static_cast<int>(Mark::PresentEnd) == VK_LATENCY_MARKER_PRESENT_END_NV &&
              static_cast<int>(Mark::InputSample) == VK_LATENCY_MARKER_INPUT_SAMPLE_NV);

class LowLatency2 final: public Common::FrameLatency::Driver {
public:
	void SetDevice(vk::Device device) { m_device = device; }

	void SetSwapchain(vk::SwapchainKHR swapchain) {
		const std::unique_lock        lock(m_mutex);
		const vk::SemaphoreTypeCreateInfo type {.semaphoreType = vk::SemaphoreType::eTimeline};
		const vk::SemaphoreCreateInfo     create {.pNext = &type};
		const vk::LatencySleepModeInfoNV  mode {
		     .lowLatencyMode  = VK_TRUE,
		     .lowLatencyBoost = Config::GetReflexMode() == Config::ReflexMode::Boost,
		     // shortcut: display.maxFps still holds back finished pictures, not the start of frames. Give it to the
		     // driver here once a run shows that its beat and that of the flips do not disturb each other.
		     .minimumIntervalUs = 0};
		m_value = 0;
		if (m_device.createSemaphore(&create, nullptr, &m_semaphore) != vk::Result::eSuccess ||
		    m_device.setLatencySleepModeNV(swapchain, &mode) != vk::Result::eSuccess) {
			Log::WriteToConsoleAndLog("WARNING: NVIDIA Reflex: the driver refused its mode; it is off.\n");
			DestroySemaphore();
			return;
		}
		m_swapchain = swapchain;
	}

	void ClearSwapchain() {
		const std::unique_lock lock(m_mutex);
		m_swapchain = nullptr;
	}

	// Once the swapchain is gone: until then the driver may still signal it.
	void DestroySemaphore() {
		m_device.destroySemaphore(m_semaphore, nullptr);
		m_semaphore = nullptr;
	}

	bool Begin(uint64_t /*frame*/, bool may_wait) override {
		const std::shared_lock lock(m_mutex);
		if (m_swapchain == nullptr || !may_wait) {
			return false;
		}
		// Not before the last signal, which came too late for its frame, has come.
		if (uint64_t reached = 0;
		    m_device.getSemaphoreCounterValue(m_semaphore, &reached) != vk::Result::eSuccess || reached < m_value) {
			return false;
		}
		const uint64_t                value = m_value + 1;
		const vk::LatencySleepInfoNV  sleep {.signalSemaphore = m_semaphore, .value = value};
		const vk::SemaphoreWaitInfo   wait {.semaphoreCount = 1, .pSemaphores = &m_semaphore, .pValues = &value};
		if (const std::unique_lock use(m_use, SWAPCHAIN_LIMIT);
		    !use || m_device.latencySleepNV(m_swapchain, &sleep) != vk::Result::eSuccess) {
			return false;
		}
		m_value = value;
		return m_device.waitSemaphores(&wait, SLEEP_LIMIT_NS) == vk::Result::eTimeout;
	}

	std::unique_lock<std::timed_mutex> Use() { return std::unique_lock(m_use); }

	void Note(Mark mark, uint64_t frame) override {
		const std::shared_lock lock(m_mutex);
		SetMarker(static_cast<vk::LatencyMarkerNV>(mark), frame);
		if (mark == Mark::RenderSubmitEnd) {
			// The game presents here. The present thread does it only once the card is done, when submissions of the
			// next frame are out already; like a frame generator it has marks of its own. PRESENT_END is also what
			// parts the frames' submissions, see Start. Not VkLatencySubmissionPresentIdNV: with it driver 621.10
			// gives each frame the card's times of the one after it.
			SetMarker(vk::LatencyMarkerNV::ePresentStart, frame);
			SetMarker(vk::LatencyMarkerNV::ePresentEnd, frame);
		}
	}

	void BeforePresent(uint64_t frame) {
		m_shown = frame != 0 ? frame : m_shown;
		const std::shared_lock lock(m_mutex);
		if (m_shown != 0) {
			SetMarker(vk::LatencyMarkerNV::eOutOfBandPresentStart, m_shown);
		}
	}
	void AfterPresent() {
		const std::shared_lock lock(m_mutex);
		if (m_shown != 0) {
			SetMarker(vk::LatencyMarkerNV::eOutOfBandPresentEnd, m_shown);
		}
		if (++m_presents % PRESENTS_PER_READ == 0) {
			ReadTimes();
		}
	}

private:
	void SetMarker(vk::LatencyMarkerNV marker, uint64_t frame) {
		if (m_swapchain != nullptr) {
			const vk::SetLatencyMarkerInfoNV info {.presentID = frame, .marker = marker};
			m_device.setLatencyMarkerNV(m_swapchain, &info);
		}
	}

	void ReadTimes() {
		if (m_swapchain == nullptr) {
			return;
		}
		std::array<vk::LatencyTimingsFrameReportNV, 64> reports;
		vk::GetLatencyMarkerInfoNV info {.timingCount = static_cast<uint32_t>(reports.size()),
		                                 .pTimings    = reports.data()};
		m_device.getLatencyTimingsNV(m_swapchain, &info);
		for (uint32_t i = 0; i < info.timingCount; ++i) {
			const auto& report = reports[i];
			// Those shown by now are complete. The driver also still has those of an earlier swapchain.
			if (report.inputSampleTimeUs > m_read_us && report.presentID <= m_shown &&
			    report.gpuRenderEndTimeUs > report.inputSampleTimeUs) {
				m_read_us = report.inputSampleTimeUs;
				Common::FrameLatency::AddCardTime(
				    static_cast<double>(report.gpuRenderEndTimeUs - report.inputSampleTimeUs) / 1000.0);
			}
		}
	}

	vk::Device        m_device;
	std::shared_mutex m_mutex; // Exclusively held to change the swapchain, which nobody may use then.
	std::timed_mutex  m_use; // See UseSwapchain. Taken after m_mutex.
	vk::SwapchainKHR  m_swapchain;
	vk::Semaphore     m_semaphore;
	uint64_t          m_value = 0; // That the last sleep signals. The game's frame thread.
	// The present thread.
	uint64_t m_shown    = 0;
	uint64_t m_read_us  = 0; // When the last frame whose times were read began.
	uint32_t m_presents = 0;
};

// Its frame generation needs its own marks and its own way into the driver.
class ByStreamline final: public Common::FrameLatency::Driver {
public:
	bool Begin(uint64_t frame, bool may_wait) override {
		Streamline::BeginFrame(frame, may_wait);
		return false;
	}
	void Note(Mark mark, uint64_t frame) override {
		if (mark != Mark::InputSample) { // Streamline no longer has it.
			Streamline::Note(static_cast<Streamline::Marker>(mark), frame);
		}
	}
};

LowLatency2  g_low_latency;
ByStreamline g_streamline;
bool         g_uses_streamline = false;
bool         g_uses_extension  = false;

} // namespace

void Start(GraphicContext& graphics) {
	const auto mode   = Config::GetReflexMode();
	const auto wanted = mode != Config::ReflexMode::Off;
	g_uses_streamline = wanted && Streamline::Enabled();
	g_uses_extension  = wanted && graphics.low_latency_enabled && !g_uses_streamline;
	if (g_uses_extension || g_uses_streamline) {
		const char* name = mode == Config::ReflexMode::Boost ? "NVIDIA Reflex on + boost" : "NVIDIA Reflex on";
		if (g_uses_extension) {
			g_low_latency.SetDevice(graphics.device);
			// Uploads and readbacks belong to no frame. With such a queue frames end at PRESENT_END, else they would
			// at vkQueuePresentKHR.
			const vk::OutOfBandQueueTypeInfoNV type {.queueType = vk::OutOfBandQueueTypeNV::eRender};
			for (const auto queue: {graphics.transfer_queue, graphics.ready_transfer_queue}) {
				if (queue != nullptr) {
					queue.notifyOutOfBandNV(&type);
				}
			}
		}
		Log::WriteToConsoleAndLog(fmt::format("{}{}\n", name, g_uses_streamline ? ", by NVIDIA Streamline" : ""));
		Common::FrameLatency::Start(g_uses_extension ? static_cast<Common::FrameLatency::Driver*>(&g_low_latency)
		                                             : &g_streamline,
		                            name);
		return;
	}
	if (wanted) {
		Log::WriteToConsoleAndLog(
		    "WARNING: NVIDIA Reflex: this card or its driver does not have it (VK_NV_low_latency2); it is off.\n");
	}
	if (PerfDiag::g_enabled) {
		Common::FrameLatency::Start(nullptr, "NVIDIA Reflex off");
	}
}

void Stop() {
	Common::FrameLatency::Stop();
	g_uses_extension = g_uses_streamline = false;
}

const void* SwapchainInfo() {
	static constexpr vk::SwapchainLatencyCreateInfoNV INFO {.latencyModeEnable = VK_TRUE};
	return g_uses_extension ? &INFO : nullptr;
}

void OnSwapchain(vk::SwapchainKHR swapchain) {
	if (g_uses_extension) [[unlikely]] {
		g_low_latency.SetSwapchain(swapchain);
	} else if (g_uses_streamline) [[unlikely]] {
		// It takes the mode only for a swapchain that is there.
		Streamline::SetReflex(Config::GetReflexMode() == Config::ReflexMode::Boost);
	}
}

void BeforeSwapchainDestroyed() {
	if (g_uses_extension) [[unlikely]] {
		g_low_latency.ClearSwapchain();
	}
}

void AfterSwapchainDestroyed() {
	if (g_uses_extension) [[unlikely]] {
		g_low_latency.DestroySemaphore();
	}
}

void BeforePresent(uint64_t frame) {
	if (g_uses_extension) [[unlikely]] {
		g_low_latency.BeforePresent(frame);
	}
}

void AfterPresent() {
	if (g_uses_extension) [[unlikely]] {
		g_low_latency.AfterPresent();
	}
}

std::unique_lock<std::timed_mutex> UseSwapchain() {
	return g_uses_extension ? g_low_latency.Use() : std::unique_lock<std::timed_mutex>();
}

bool IsKnownError(std::string_view message) {
	return g_uses_extension && message.find("THREADING ERROR") != std::string_view::npos &&
	       message.find("VkSwapchainKHR") != std::string_view::npos &&
	       message.find("vkLatencySleepNV") == std::string_view::npos &&
	       message.find("vkDestroySwapchainKHR") == std::string_view::npos;
}

} // namespace Libs::Graphics::Reflex
