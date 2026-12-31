#include "graphics/presentation/performanceOverlay.h"

#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/frameLatency.h"
#include "common/hostStats.h"
#include "common/localization.h"
#include "graphics/host_gpu/graphicContext.h"
#include "imgui.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

namespace Libs::Graphics {

namespace {

using Clock   = std::chrono::steady_clock;
using Counter = Common::DebugCounters::Counter;
using Peak    = Common::DebugCounters::Peak;

constexpr auto   REFRESH_INTERVAL  = std::chrono::seconds(1);
constexpr size_t FRAME_HISTORY     = 120;
constexpr float  FRAME_GRAPH_MS    = 50.0f;
constexpr float  FRAME_TIME_GOOD   = 17.5f;
constexpr float  FRAME_TIME_MEDIUM = 34.0f;
constexpr size_t COUNTER_COUNT     = static_cast<size_t>(Counter::Count);
constexpr auto   HITCH_WINDOW      = std::chrono::seconds(10);
// At least 50 ms per hitch means at most 200 can finish in a ten-second window.
constexpr size_t HITCH_HISTORY     = 256;

using CounterTotals = std::array<uint64_t, COUNTER_COUNT>;

CounterTotals ReadCounters() {
	CounterTotals totals {};
	for (size_t i = 0; i < totals.size(); i++) {
		totals[i] = Common::DebugCounters::Get(static_cast<Counter>(i));
	}
	return totals;
}

struct Hitch {
	Clock::time_point time {};
	float             ms = 0.0f;
	CounterTotals     deltas {};
};

// Tables as wide as their columns; the default fills the window, which an auto-resizing
// window then never shrinks.
constexpr ImGuiTableFlags TABLE_FLAGS =
    ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoHostExtendX;

constexpr ImU32 GOOD    = IM_COL32(96, 220, 120, 255);
constexpr ImU32 MEDIUM  = IM_COL32(230, 195, 60, 255);
constexpr ImU32 BAD     = IM_COL32(235, 80, 70, 255);
constexpr ImU32 NEUTRAL = IM_COL32(160, 160, 160, 255);

struct FrameWindow {
	std::array<float, FRAME_HISTORY> intervals_ms {};
	size_t                           next         = 0;
	size_t                           count        = 0;
	uint32_t                         flips        = 0;
	uint32_t                         generated    = 0; // Shown besides the flips.
	float                            max_ms       = 0.0f;
	uint32_t                         guest_width  = 0;
	uint32_t                         guest_height = 0;
	Clock::time_point                last_flip    = {};
	Clock::time_point                window_start = {};
	CounterTotals                    flip_totals {};
	float                            average_ms = 0.0f;
	std::array<Hitch, HITCH_HISTORY> hitches {};
	size_t                           next_hitch = 0;

	void Record(Clock::time_point now, const CounterTotals& totals) {
		if (window_start == Clock::time_point {}) {
			window_start = now;
		}
		if (last_flip != Clock::time_point {}) {
			const float ms     = std::chrono::duration<float, std::milli>(now - last_flip).count();
			intervals_ms[next] = ms;
			next               = (next + 1) % FRAME_HISTORY;
			count              = std::min(count + 1, FRAME_HISTORY);
			max_ms             = std::max(max_ms, ms);
			if (average_ms > 0.0f && ms > 50.0f && ms >= 2.0f * average_ms) {
				auto& hitch = hitches[next_hitch];
				hitch.time  = now;
				hitch.ms    = ms;
				// Timers publish on completion; concurrent/nested work can overlap frames.
				for (size_t i = 0; i < totals.size(); i++) {
					hitch.deltas[i] = totals[i] - flip_totals[i];
				}
				next_hitch = (next_hitch + 1) % HITCH_HISTORY;
			}
			average_ms = average_ms > 0.0f ? average_ms * 0.95f + ms * 0.05f : ms;
		}
		flip_totals = totals;
		last_flip   = now;
		flips++;
	}

	size_t RecentHitches(Clock::time_point now) const {
		return std::count_if(hitches.begin(), hitches.end(), [now](const Hitch& hitch) {
			return hitch.ms > 0.0f && hitch.time <= now && now - hitch.time < HITCH_WINDOW;
		});
	}
};

// Shown values, recomputed once per refresh interval.
struct Snapshot {
	double                              fps          = 0.0;
	double                              generated_fps = 0.0;
	double                              frame_ms     = 0.0;
	double                              max_frame_ms = 0.0;
	double                              low_fps      = 0.0; // From the 99th percentile.
	double                              stalled_s    = 0.0;
	uint32_t                            guest_width  = 0;
	uint32_t                            guest_height = 0;
	std::array<double, COUNTER_COUNT>   rates {};
	std::array<uint64_t, COUNTER_COUNT> totals {};
	CounterTotals                       deltas {};
	uint32_t                            frame_count = 0;
	size_t                              recent_hitches = 0;
	Hitch                               last_hitch;
	std::string                         hitch_activity;
	uint64_t                            shader_compile_peak_ns  = 0;
	uint64_t                            pipeline_create_peak_ns = 0;
	Common::HostStats                   host;
	std::optional<uint64_t>             device_memory;
	uint64_t                            device_budget = 0;
	std::array<GraphicContext::HeapUsage, VK_MAX_MEMORY_HEAPS> heaps {};
	uint32_t                                                   heap_count = 0;
	std::array<float, FRAME_HISTORY>                           history {};
	size_t                                                     history_count = 0;
	Clock::time_point                                          sample_time {};
	LibKernel::Memory::DebugStats                              guest_memory;
};

std::mutex            g_frame_mutex;
FrameWindow           g_frames;
std::atomic<uint64_t> g_generation {0};
std::atomic<bool>     g_details {false};
std::atomic<uint64_t> g_revision {0};

std::mutex                  g_host_mutex;
Common::HostStats           g_host_stats;
uint64_t                    g_host_generation = 0;
std::condition_variable_any g_sampler_wait;
std::jthread                g_sampler;

void SetOverlayEnabled(bool enabled) {
	{
		std::scoped_lock lock(g_host_mutex);
		if (enabled) {
			std::scoped_lock frame_lock(g_frame_mutex);
			g_frames = {};
			g_generation.fetch_add(1, std::memory_order_release);
		}
		Common::DebugCounters::SetEnabled(enabled);
	}
	g_sampler_wait.notify_all();
}

bool GuestStalled(Clock::time_point now) {
	std::scoped_lock lock(g_frame_mutex);
	return now - g_frames.last_flip >= REFRESH_INTERVAL;
}

// Host statistics can block for milliseconds (IOKit, thread enumeration), so sample them off
// the present path. While the guest stops flipping (loading screens), ask for one repaint per
// interval.
void SamplerThread(const std::stop_token& stop) {
	std::optional<Common::HostStatsSampler> sampler;
	uint64_t                                sampled_generation = 0;
	std::unique_lock                        lock(g_host_mutex);
	while (!stop.stop_requested()) {
		g_sampler_wait.wait(lock, stop, [] { return Common::DebugCounters::Enabled(); });
		if (stop.stop_requested()) {
			break;
		}
		const auto generation = g_generation.load(std::memory_order_acquire);
		lock.unlock();
		if (!sampler || generation != sampled_generation) {
			sampler.emplace();
			sampled_generation = generation;
		}
		auto stats = sampler->Sample();
		lock.lock();
		g_host_stats      = std::move(stats);
		g_host_generation = generation;
		if (Common::DebugCounters::Enabled() && GuestStalled(Clock::now())) {
			g_revision.fetch_add(1, std::memory_order_acq_rel);
		}
		g_sampler_wait.wait_for(lock, stop, REFRESH_INTERVAL, [generation] {
			return !Common::DebugCounters::Enabled() ||
			       generation != g_generation.load(std::memory_order_acquire);
		});
	}
}

void EnsureSampler() {
	static std::once_flag once;
	std::call_once(once, [] { g_sampler = std::jthread(SamplerThread); });
}

ImU32 FrameTimeColor(double ms) {
	if (ms <= FRAME_TIME_GOOD) {
		return GOOD;
	}
	return ms <= FRAME_TIME_MEDIUM ? MEDIUM : BAD;
}

// Green below `warn`, yellow below `bad`, red above.
ImU32 LevelColor(double value, double warn, double bad) {
	if (value < warn) {
		return GOOD;
	}
	return value < bad ? MEDIUM : BAD;
}

ImVec4 Color(ImU32 color) {
	return ImGui::ColorConvertU32ToFloat4(color);
}

// Catalog text for the console language, null-terminated for ImGui.
const char* Translate(const char* key) {
	return Common::Localization::Get(Config::GetConsoleLanguage(), key).data();
}

// Numbers come formatted from Fmt, whose formats the compiler checks; catalogs only place them.
std::string Translate(const char* key, std::initializer_list<std::string_view> values) {
	return Common::Localization::Format(Config::GetConsoleLanguage(), key, values);
}

const char* NotAvailable() {
	return Translate("performance.not_available");
}

std::string Bytes(uint64_t bytes) {
	constexpr double GIB = 1024.0 * 1024.0 * 1024.0;
	constexpr double MIB = 1024.0 * 1024.0;
	char             buffer[32];
	if (static_cast<double>(bytes) >= GIB) {
		std::snprintf(buffer, sizeof(buffer), "%.2f GB", static_cast<double>(bytes) / GIB);
	} else {
		std::snprintf(buffer, sizeof(buffer), "%.0f MB", static_cast<double>(bytes) / MIB);
	}
	return buffer;
}

std::string Bytes(std::optional<uint64_t> bytes) {
	return bytes ? Bytes(*bytes) : NotAvailable();
}

std::string Throughput(double bytes_per_second) {
	char buffer[32];
	std::snprintf(buffer, sizeof(buffer), "%.1f MB/s", bytes_per_second / (1024.0 * 1024.0));
	return buffer;
}

std::string Percent(std::optional<double> value) {
	if (!value) {
		return NotAvailable();
	}
	char buffer[16];
	std::snprintf(buffer, sizeof(buffer), "%.0f%%", *value);
	return buffer;
}

void Row(const char* label, const std::string& value, std::optional<ImU32> color = std::nullopt) {
	ImGui::TableNextRow();
	ImGui::TableNextColumn();
	ImGui::TextDisabled("%s", label);
	ImGui::TableNextColumn();
	if (color) {
		ImGui::TextColored(Color(*color), "%s", value.c_str());
	} else {
		ImGui::TextUnformatted(value.c_str());
	}
}

[[gnu::format(printf, 1, 2)]] std::string Fmt(const char* format, ...) {
	char    buffer[128];
	va_list args;
	va_start(args, format);
	std::vsnprintf(buffer, sizeof(buffer), format, args);
	va_end(args);
	return buffer;
}

// A row that belongs to the one above it.
void SubRow(const std::string& label, const std::string& value,
            std::optional<ImU32> color = std::nullopt) {
	Row(("  " + label).c_str(), value, color);
}

// The key is the table's id, which has to stay unique whatever the translations are.
bool BeginSection(const char* title_key) {
	ImGui::SeparatorText(Translate(title_key));
	return ImGui::BeginTable(title_key, 2, TABLE_FLAGS);
}

void DrawFrameGraph(const std::array<float, FRAME_HISTORY>& history, size_t count, float width,
                    float height) {
	const ImVec2 origin = ImGui::GetCursorScreenPos();
	auto*        draw   = ImGui::GetWindowDrawList();
	draw->AddRectFilled(origin, {origin.x + width, origin.y + height}, IM_COL32(0, 0, 0, 90));
	const auto y_of = [&](float ms) {
		return origin.y + height - std::min(ms, FRAME_GRAPH_MS) / FRAME_GRAPH_MS * height;
	};
	for (const float reference: {1000.0f / 60.0f, 1000.0f / 30.0f}) {
		draw->AddLine({origin.x, y_of(reference)}, {origin.x + width, y_of(reference)},
		              IM_COL32(255, 255, 255, 45));
	}
	const float bar = width / static_cast<float>(FRAME_HISTORY);
	for (size_t i = 0; i < count; i++) {
		const float ms = history[i];
		const float x  = origin.x + width - static_cast<float>(count - i) * bar;
		draw->AddRectFilled({x, y_of(ms)}, {x + std::max(bar - 1.0f, 1.0f), origin.y + height},
		                    FrameTimeColor(ms));
	}
	ImGui::Dummy({width, height});
}

const char* PressureName(Common::MemoryPressure pressure) {
	switch (pressure) {
		case Common::MemoryPressure::Normal: return Translate("performance.pressure.normal");
		case Common::MemoryPressure::Warning: return Translate("performance.pressure.warning");
		case Common::MemoryPressure::Critical: return Translate("performance.pressure.critical");
		case Common::MemoryPressure::Unknown: break;
	}
	return NotAvailable();
}

ImU32 PressureColor(Common::MemoryPressure pressure) {
	switch (pressure) {
		case Common::MemoryPressure::Normal: return GOOD;
		case Common::MemoryPressure::Warning: return MEDIUM;
		case Common::MemoryPressure::Critical: return BAD;
		case Common::MemoryPressure::Unknown: break;
	}
	return NEUTRAL;
}

const char* ThermalName(Common::ThermalPressure thermal) {
	switch (thermal) {
		case Common::ThermalPressure::Nominal: return Translate("performance.thermal.nominal");
		case Common::ThermalPressure::Moderate: return Translate("performance.thermal.moderate");
		case Common::ThermalPressure::Heavy: return Translate("performance.thermal.heavy");
		case Common::ThermalPressure::Critical: return Translate("performance.thermal.critical");
		case Common::ThermalPressure::Unknown: break;
	}
	return NotAvailable();
}

ImU32 ThermalColor(Common::ThermalPressure thermal) {
	switch (thermal) {
		case Common::ThermalPressure::Nominal: return GOOD;
		case Common::ThermalPressure::Moderate: return MEDIUM;
		case Common::ThermalPressure::Heavy:
		case Common::ThermalPressure::Critical: return BAD;
		case Common::ThermalPressure::Unknown: break;
	}
	return NEUTRAL;
}

const char* PresentModeName(Config::PresentMode mode) {
	switch (mode) {
		case Config::PresentMode::Fifo: return "FIFO";
		case Config::PresentMode::Mailbox: return "Mailbox";
		case Config::PresentMode::Immediate: return "Immediate";
	}
	return "?";
}

double Rate(const Snapshot& shown, Counter counter) {
	return shown.rates[static_cast<size_t>(counter)];
}

uint64_t Total(const Snapshot& shown, Counter counter) {
	return shown.totals[static_cast<size_t>(counter)];
}

void TransferRow(const Snapshot& shown, const char* label, Counter upload, Counter download) {
	Row(label, Translate("performance.transfer",
	                     {Throughput(Rate(shown, upload)), Throughput(Rate(shown, download))}));
}

void GpuActivityRows(const Snapshot& shown) {
	const auto draws = Rate(shown, Counter::Draws);
	Row(Translate("performance.draw_calls"),
	    Translate("performance.per_frame_and_second",
	              {Fmt("%.0f", draws / std::max(shown.fps, 1.0)), Fmt("%.0f", draws)}));
	// Includes present pacing waits, so a high value alone is not a stall.
	Row(Translate("performance.cpu_waiting_on_gpu"),
	    Translate("performance.cpu_waiting_on_gpu.value",
	              {Fmt("%.0f", Rate(shown, Counter::GpuWaitNs) / 1e6),
	               Fmt("%.0f", Rate(shown, Counter::GpuWaits))}));
	Row(Translate("performance.metadata_readbacks"),
	    Fmt("%.0f ms/s  (%.0f/s)", Rate(shown, Counter::ColorMetadataReadbackNs) / 1e6,
	        Rate(shown, Counter::ColorMetadataReadbacks)));
	Row(Translate("performance.metadata_checks"),
	    Fmt("%.0f/s", Rate(shown, Counter::ColorMetadataChecks)));
}

void CompilationRows(const Snapshot& shown) {
	const auto row = [&](const char* label, Counter count_counter, Counter duration_counter,
	                     uint64_t peak_ns) {
		const auto count = Total(shown, count_counter);
		Row(label,
		    Translate(
		        "performance.compile.value",
		        {Fmt("%llu", static_cast<unsigned long long>(count)),
				 Fmt("%.1f", count != 0 ? static_cast<double>(Total(shown, duration_counter)) /
				                              1e6 / static_cast<double>(count)
				                        : 0.0),
				 Fmt("%.1f", static_cast<double>(peak_ns) / 1e6)}),
		    Rate(shown, count_counter) > 0.0 ? MEDIUM : GOOD);
	};
	row(Translate("performance.shader_recompiler"), Counter::ShadersCompiled,
	    Counter::ShaderCompileNs, shown.shader_compile_peak_ns);
	row(Translate("performance.pipeline_compile"), Counter::PipelinesCreated,
	    Counter::PipelineCreateNs, shown.pipeline_create_peak_ns);
}

// Until Windows has the picture; the screen comes on top.
void LatencyRow() {
	if (const double ms = Common::FrameLatency::RecentMs(); ms > 0.0) {
		Row(Translate("performance.controller_to_present"), Fmt("%.0f ms", ms));
	}
}

void FrameTimingRows(const Snapshot& shown) {
	const auto ms = [&](Counter counter) {
		return static_cast<double>(shown.deltas[static_cast<size_t>(counter)]) / 1e6;
	};
	const auto row = [&](const char* label, double first, double second) {
		Row(label, shown.frame_count > 0
		               ? Fmt("%.1f / %.1f", first / shown.frame_count, second / shown.frame_count)
					   : NotAvailable());
	};
	row(Translate("performance.guest_gpu_compile"), ms(Counter::GpuThreadBusyNs),
	    ms(Counter::ShaderCompileNs) + ms(Counter::PipelineCreateNs));
	row(Translate("performance.gpu_wait_present"), ms(Counter::GpuWaitNs), ms(Counter::PresentNs));
	row(Translate("performance.acquire_overlay"), ms(Counter::PresentAcquireNs),
	    ms(Counter::OverlayNs));
}

std::string HitchActivity(const Hitch& hitch) {
	const auto delta = [&](Counter counter) {
		return static_cast<double>(hitch.deltas[static_cast<size_t>(counter)]);
	};
	const auto ms = [&](Counter counter) { return delta(counter) / 1e6; };
	struct Activity {
		const char* key;
		double      ms;
	};
	std::array activity {
	    Activity {"performance.activity.compile",
		          ms(Counter::ShaderCompileNs) + ms(Counter::PipelineCreateNs)},
	    Activity {"performance.activity.gpu_wait", ms(Counter::GpuWaitNs)},
	    Activity {"performance.activity.readback", ms(Counter::ColorMetadataReadbackNs)},
	    Activity {"performance.activity.acquire", ms(Counter::PresentAcquireNs)},
	    Activity {"performance.activity.overlay", ms(Counter::OverlayNs)},
	    Activity {"performance.activity.other_present",
		          std::max(0.0, ms(Counter::PresentNs) - ms(Counter::PresentAcquireNs) -
		                            ms(Counter::OverlayNs))}};
	std::partial_sort(activity.begin(), activity.begin() + 2, activity.end(),
	                  [](const Activity& a, const Activity& b) { return a.ms > b.ms; });
	std::string text;
	size_t      count = 0;
	const auto  add   = [&](bool include, const std::string& hint) {
		if (include && count < 2) {
			text += (count++ == 0 ? "" : ", ") + hint;
		}
	};
	for (const auto& item: std::span(activity).first<2>()) {
		add(item.ms >= std::max(1.0, hitch.ms * 0.1),
		    Translate(item.key) + Fmt(" %.0f ms", item.ms));
	}
	const double uploads =
	    (delta(Counter::TextureUploadBytes) + delta(Counter::BufferUploadBytes)) /
	    (1024.0 * 1024.0);
	const double reads = delta(Counter::GuestFileReadBytes) / (1024.0 * 1024.0);
	add(delta(Counter::SwapchainRecreations) > 0,
	    Translate("performance.activity.swapchain_rebuild"));
	add(uploads >= 8.0, Translate("performance.activity.uploads", {Fmt("%.0f", uploads)}));
	add(reads >= 1.0, Translate("performance.activity.file_reads", {Fmt("%.0f", reads)}));
	if (text.empty()) {
		add(ms(Counter::GpuThreadBusyNs) >= std::max(1.0, hitch.ms * 0.1),
		    Translate("performance.activity.guest_gpu",
		              {Fmt("%.0f", ms(Counter::GpuThreadBusyNs))}));
	}
	return text.empty() ? Translate("performance.activity.none") : text;
}

void Refresh(Snapshot& shown, const GraphicContext& graphics, Clock::time_point now,
             uint64_t generation) {
	const double seconds = shown.sample_time == Clock::time_point {}
	                           ? 0.0
	                           : std::chrono::duration<double>(now - shown.sample_time).count();
	for (size_t i = 0; i < COUNTER_COUNT; i++) {
		const auto value = Common::DebugCounters::Get(static_cast<Counter>(i));
		shown.deltas[i] = seconds > 0.0 ? value - shown.totals[i] : 0;
		shown.rates[i] =
		    seconds > 0.0 ? static_cast<double>(shown.deltas[i]) / seconds : 0.0;
		shown.totals[i] = value;
	}
	if (seconds <= 0.0) {
		shown.frame_count = 0;
	}
	shown.shader_compile_peak_ns  = Common::DebugCounters::Get(Peak::ShaderCompileNs);
	shown.pipeline_create_peak_ns = Common::DebugCounters::Get(Peak::PipelineCreateNs);
	shown.sample_time             = now;
	{
		std::scoped_lock lock(g_host_mutex);
		if (g_host_generation == generation) {
			shown.host = g_host_stats;
		}
	}
	shown.heap_count = graphics.GetHeapUsage(shown.heaps);
	shown.device_memory =
	    graphics.CanReportMemoryUsage() ? std::optional<uint64_t>(0) : std::nullopt;
	shown.device_budget = 0;
	const bool discrete =
	    graphics.GetPhysicalDeviceProperties().deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	for (uint32_t i = 0; i < shown.heap_count; i++) {
		const auto& heap = shown.heaps[i];
		if (shown.device_memory && (!discrete || heap.device_local)) {
			*shown.device_memory += heap.usage;
			shown.device_budget += heap.budget;
		}
	}
	if (g_details.load(std::memory_order_acquire)) {
		shown.guest_memory = LibKernel::Memory::GetDebugStats();
	}
}

void DrawCompact(const Snapshot& shown) {
	if (!ImGui::BeginTable("##performance", 2, TABLE_FLAGS)) {
		return;
	}
	const auto& host = shown.host;
	if (shown.max_frame_ms > 0.0) {
		Row(Translate("performance.worst_frame"), Fmt("%.1f ms", shown.max_frame_ms),
		    FrameTimeColor(shown.max_frame_ms));
	}
	LatencyRow();
	Row(Translate("performance.cpu"),
	    host.process_cpu_percent
	        ? Translate("performance.cpu.value",
			            {Fmt("%.0f", *host.process_cpu_percent), Fmt("%u", host.logical_cores)})
			: NotAvailable());
	Row(Translate("performance.gpu"), Percent(host.gpu_percent));
	GpuActivityRows(shown);
	CompilationRows(shown);
	if (shown.device_memory) {
		Row(Translate("performance.gpu_memory"),
		    Bytes(*shown.device_memory) + " / " + Bytes(shown.device_budget));
	}
	TransferRow(shown, Translate("performance.texture_transfers"), Counter::TextureUploadBytes,
	            Counter::TextureDownloadBytes);
	TransferRow(shown, Translate("performance.buffer_transfers"), Counter::BufferUploadBytes,
	            Counter::BufferDownloadBytes);
	Row(Translate("performance.card_copies"), Throughput(Rate(shown, Counter::CardCopyBytes)));
	Row(Translate("performance.emulator_ram"), Bytes(host.process_memory));
	if (host.system_memory_used && host.system_memory_total) {
		Row(Translate("performance.system_ram"),
		    Bytes(*host.system_memory_used) + " / " + Bytes(*host.system_memory_total));
	}
	ImGui::EndTable();
}

void DrawFramesAndCpu(const Snapshot& shown, vk::Extent2D extent) {
	const auto& host = shown.host;
	if (BeginSection("performance.frames")) {
		if (shown.low_fps > 0.0) {
			Row(Translate("performance.low_fps"), Fmt("%.1f FPS", shown.low_fps),
			    FrameTimeColor(1000.0 / shown.low_fps));
		}
		Row(Translate("performance.worst_frame"), Fmt("%.1f ms", shown.max_frame_ms),
		    FrameTimeColor(shown.max_frame_ms));
		LatencyRow();
		Row(Translate("performance.hitches"), Fmt("%zu", shown.recent_hitches),
		    shown.recent_hitches > 0 ? MEDIUM : GOOD);
		if (shown.last_hitch.ms > 0.0f) {
			Row(Translate("performance.last_hitch"),
			    Translate("performance.last_hitch.value",
			              {Fmt("%.0f", shown.last_hitch.ms),
			               Fmt("%.0f", std::chrono::duration<double>(shown.sample_time -
			                                                         shown.last_hitch.time)
			                               .count())}));
			SubRow(Translate("performance.activity"), shown.hitch_activity);
		}
		Row(Translate("performance.guest_output"),
		    shown.guest_width != 0 ? Fmt("%ux%u", shown.guest_width, shown.guest_height)
		                           : NotAvailable());
		Row(Translate("performance.window"),
		    Fmt("%ux%u  %s  %u Hz", extent.width, extent.height,
		        PresentModeName(Config::GetPresentMode()), Config::GetVblankFrequency()));
		Row(Translate("performance.flips"),
		    Translate("performance.flips.value",
		              {Fmt("%.0f", Rate(shown, Counter::FlipsRequested))}));
		const auto rejected = Rate(shown, Counter::FlipsRejected);
		Row(Translate("performance.flip_queue_full"), Fmt("%.0f/s", rejected),
		    rejected > 0.0 ? BAD : GOOD);
		const auto late = Rate(shown, Counter::LateVblanks);
		Row(Translate("performance.late_vblanks"), Fmt("%.0f/s", late),
		    LevelColor(late, 1.0, 10.0));
		Row(Translate("performance.swapchain_rebuilds"),
		    Translate("performance.swapchain_rebuilds.value",
		              {Fmt("%llu", static_cast<unsigned long long>(
		                               Total(shown, Counter::SwapchainRecreations))),
		               Fmt("%llu", static_cast<unsigned long long>(
		                               Total(shown, Counter::DroppedPresents)))}));
		ImGui::EndTable();
	}
	if (BeginSection("performance.cpu")) {
		Row(Translate("performance.emulator"),
		    host.process_cpu_percent
		        ? Translate("performance.emulator.value",
				            {Fmt("%.0f", *host.process_cpu_percent), Fmt("%u", host.logical_cores),
				             Fmt("%.1f", *host.process_cpu_percent * host.logical_cores / 100.0)})
				: NotAvailable());
		Row(Translate("performance.machine"), Percent(host.system_cpu_percent),
		    host.system_cpu_percent ? std::optional(LevelColor(*host.system_cpu_percent, 70, 90))
		                            : std::nullopt);
		if (host.thread_count) {
			Row(Translate("performance.host_threads"), Fmt("%u", *host.thread_count));
		}
		for (const auto& thread: host.busiest_threads) {
			SubRow(Fmt("%.24s", thread.name.c_str()),
			       Translate("performance.thread.value",
			                 {Fmt("%.0f", thread.cpu_percent),
			                  shown.frame_count > 0 && shown.fps > 0.0
			                      ? Fmt("~%.1f", thread.cpu_percent * 10.0 / shown.fps)
								  : NotAvailable()}),
			       LevelColor(thread.cpu_percent, 70, 95));
		}
		if (host.context_switches_per_s) {
			Row(Translate("performance.context_switches"),
			    Fmt("%.0f/s", *host.context_switches_per_s));
		}
		if (host.page_faults_per_s) {
			Row(Translate("performance.page_faults"),
			    Translate("performance.page_faults.value",
			              {Fmt("%.0f", *host.page_faults_per_s),
			               Fmt("%.0f", host.page_ins_per_s.value_or(0.0))}));
		}
		Row(Translate("performance.thermal"), ThermalName(host.thermal_pressure),
		    ThermalColor(host.thermal_pressure));
		const auto emulated = Rate(shown, Counter::EmulatedInstructions);
		Row(Translate("performance.emulated_instructions"), Fmt("%.0f/s", emulated),
		    LevelColor(emulated, 1000, 100000));
		const auto unresolved = Rate(shown, Counter::UnresolvedImportCalls);
		Row(Translate("performance.missing_hle_calls"),
		    Translate("performance.rate_and_total",
		              {Fmt("%.0f", unresolved),
		               Fmt("%llu", static_cast<unsigned long long>(
		                               Total(shown, Counter::UnresolvedImportCalls)))}),
		    unresolved > 0.0 ? MEDIUM : GOOD);
		ImGui::EndTable();
	}
}

std::string GpuName(const Common::HostStats& host, const GraphicContext& graphics) {
	if (host.gpu_model.empty()) {
		return graphics.GetPhysicalDeviceProperties().deviceName.data();
	}
	return host.gpu_cores
	           ? Translate("performance.device.value", {host.gpu_model, Fmt("%u", *host.gpu_cores)})
			   : host.gpu_model;
}

void DrawGpu(const Snapshot& shown, const GraphicContext& graphics) {
	const auto& host = shown.host;
	if (BeginSection("performance.gpu")) {
		Row(Translate("performance.device"), GpuName(host, graphics));
		Row(Translate("performance.utilization"), Percent(host.gpu_percent),
		    host.gpu_percent ? std::optional(LevelColor(*host.gpu_percent, 80, 95)) : std::nullopt);
		if (host.gpu_renderer_percent || host.gpu_tiler_percent) {
			Row(Translate("performance.renderer_tiler"),
			    Percent(host.gpu_renderer_percent) + " / " + Percent(host.gpu_tiler_percent));
		}
		if (host.gpu_memory_in_use) {
			Row(Translate("performance.driver_memory"),
			    Translate("performance.driver_memory.value",
			              {Bytes(*host.gpu_memory_in_use), Bytes(host.gpu_memory_allocated)}));
		}
		if (host.gpu_recoveries) {
			Row(Translate("performance.gpu_resets"),
			    Fmt("%llu", static_cast<unsigned long long>(*host.gpu_recoveries)),
			    *host.gpu_recoveries > 0 ? BAD : GOOD);
		}
		const double fps = std::max(shown.fps, 1.0);
		GpuActivityRows(shown);
		Row(Translate("performance.instances"),
		    Translate("performance.per_frame",
		              {Fmt("%.0f", Rate(shown, Counter::DrawInstances) / fps)}));
		Row(Translate("performance.indirect_draws"),
		    Fmt("%.0f/s", Rate(shown, Counter::IndirectDraws)));
		Row(Translate("performance.dispatches"),
		    Translate("performance.per_frame_and_second",
		              {Fmt("%.0f", Rate(shown, Counter::Dispatches) / fps),
		               Fmt("%.0f", Rate(shown, Counter::Dispatches))}));
		Row(Translate("performance.queue_submits"),
		    Fmt("%.0f/s", Rate(shown, Counter::QueueSubmits)));
		const auto faults = Rate(shown, Counter::GpuFaults);
		Row(Translate("performance.write_tracking_faults"), Fmt("%.0f/s", faults),
		    LevelColor(faults, 20000, 100000));
		CompilationRows(shown);
		ImGui::EndTable();
	}
	if (BeginSection("performance.frame_activity")) {
		FrameTimingRows(shown);
		ImGui::EndTable();
	}
	ImGui::TextDisabled("%s", Translate("performance.frame_activity.note"));
	if (BeginSection("performance.gpu_memory")) {
		if (shown.device_memory) {
			const double share = shown.device_budget != 0
			                         ? static_cast<double>(*shown.device_memory) /
			                               static_cast<double>(shown.device_budget) * 100.0
			                         : 0.0;
			Row(Translate("performance.vulkan_budget"),
			    Bytes(*shown.device_memory) + " / " + Bytes(shown.device_budget),
			    LevelColor(share, 80, 95));
		}
		for (size_t heap = 0; heap < shown.heap_count; heap++) {
			const auto& usage = shown.heaps[heap];
			SubRow(Translate(usage.device_local ? "performance.heap_device" : "performance.heap",
			                 {Fmt("%zu", heap)}),
			       Translate("performance.heap.value", {Bytes(usage.usage), Bytes(usage.budget),
			                                            Fmt("%u", usage.allocations)}));
		}
		TransferRow(shown, Translate("performance.texture_transfers"), Counter::TextureUploadBytes,
		            Counter::TextureDownloadBytes);
		Row(Translate("performance.texture_evictions"),
		    Fmt("%.0f/s", Rate(shown, Counter::TextureEvictions)));
		TransferRow(shown, Translate("performance.buffer_transfers"), Counter::BufferUploadBytes,
		            Counter::BufferDownloadBytes);
		Row(Translate("performance.buffer_evictions"),
		    Fmt("%.0f/s", Rate(shown, Counter::BufferEvictions)));
		Row(Translate("performance.card_copies"), Throughput(Rate(shown, Counter::CardCopyBytes)));
		ImGui::EndTable();
	}
}

void DrawMemoryAndIo(const Snapshot& shown) {
	const auto& host  = shown.host;
	const auto& guest = shown.guest_memory;
	if (BeginSection("performance.ps5_memory")) {
		const auto direct_used = guest.direct_allocated + guest.pooled_allocated;
		Row(Translate("performance.direct"), Bytes(direct_used) + " / " + Bytes(guest.direct_total),
		    LevelColor(guest.direct_total != 0 ? static_cast<double>(direct_used) /
		                                             static_cast<double>(guest.direct_total) * 100.0
		                                       : 0.0,
		               85, 97));
		SubRow(Translate("performance.mapped"), Bytes(guest.direct_mapped));
		SubRow(Translate("performance.pool"),
		       Translate("performance.pool.value",
		                 {Bytes(guest.pooled_allocated), Bytes(guest.pool_committed)}));
		Row(Translate("performance.flexible"),
		    Bytes(guest.flexible_used) + " / " + Bytes(guest.flexible_total));
		Row(Translate("performance.extended"), Bytes(guest.automatic_allocated));
		// Past its total a side sees no page-table entries available.
		const auto percent = std::max(guest.cpu_page_entries * 100 / guest.cpu_page_entries_total,
		                              guest.gpu_page_entries * 100 / guest.gpu_page_entries_total);
		Row(Translate("performance.page_table"),
		    Fmt("CPU %llu / %llu  GPU %llu / %llu",
		        static_cast<unsigned long long>(guest.cpu_page_entries),
		        static_cast<unsigned long long>(guest.cpu_page_entries_total),
		        static_cast<unsigned long long>(guest.gpu_page_entries),
		        static_cast<unsigned long long>(guest.gpu_page_entries_total)),
		    LevelColor(static_cast<double>(percent), 90, 100));
		ImGui::EndTable();
	}
	if (BeginSection("performance.emulator_process")) {
		Row(Translate("performance.footprint"), Bytes(host.process_memory));
		Row(Translate("performance.resident"), Bytes(host.process_resident));
		if (host.process_compressed) {
			Row(Translate("performance.compressed_swapped"), Bytes(*host.process_compressed),
			    *host.process_compressed > (1ull << 30u) ? MEDIUM : GOOD);
		}
		Row(Translate("performance.file_backed"), Bytes(host.process_file_backed));
		Row(Translate("performance.address_space"), Bytes(host.process_virtual));
		ImGui::EndTable();
	}
	if (BeginSection("performance.system_memory")) {
		if (host.system_memory_used && host.system_memory_total) {
			Row(Translate("performance.used"),
			    Bytes(*host.system_memory_used) + " / " + Bytes(*host.system_memory_total));
		}
		if (host.system_wired) {
			Row(Translate("performance.wired"), Bytes(*host.system_wired));
		}
		if (host.system_compressed) {
			Row(Translate("performance.compressed"), Bytes(*host.system_compressed));
		}
		Row(Translate("performance.cached_files"), Bytes(host.system_cached));
		Row(Translate("performance.free"), Bytes(host.system_free));
		if (host.swap_used) {
			Row(Translate("performance.swap"),
			    Bytes(*host.swap_used) + " / " + Bytes(host.swap_total),
			    *host.swap_used > (4ull << 30u) ? MEDIUM : GOOD);
		}
		Row(Translate("performance.pressure"), PressureName(host.memory_pressure),
		    PressureColor(host.memory_pressure));
		ImGui::EndTable();
	}
	if (BeginSection("performance.io_audio")) {
		Row(Translate("performance.disk_read_write"),
		    Throughput(host.disk_read_per_s.value_or(0.0)) + " / " +
		        Throughput(host.disk_write_per_s.value_or(0.0)));
		Row(Translate("performance.guest_file_read_write"),
		    Throughput(Rate(shown, Counter::GuestFileReadBytes)) + " / " +
		        Throughput(Rate(shown, Counter::GuestFileWriteBytes)));
		Row(Translate("performance.kernel_apr_reads"),
		    Translate("performance.kernel_apr_reads.value",
		              {Fmt("%.0f", Rate(shown, Counter::KernelFileReads)),
		               Fmt("%.0f", Rate(shown, Counter::AprReads)),
		               Throughput(Rate(shown, Counter::AprReadBytes))}));
		Row(Translate("performance.apr_open_read_copy"),
		    Fmt("%.1f / %.1f / %.1f ms/s", Rate(shown, Counter::AprOpenNs) / 1e6,
		        Rate(shown, Counter::AprReadNs) / 1e6, Rate(shown, Counter::AprCopyNs) / 1e6));
		Row(Translate("performance.apr_waits"),
		    Translate("performance.apr_waits.value",
		              {Fmt("%.1f", Rate(shown, Counter::AprWaitNs) / 1e6),
		               Fmt("%llu", static_cast<unsigned long long>(
		                               Common::DebugCounters::Get(Peak::AprQueueLength)))}));
		const auto underruns = Rate(shown, Counter::AudioUnderruns);
		Row(Translate("performance.audio_underruns"),
		    Translate("performance.rate_and_total",
		              {Fmt("%.0f", underruns), Fmt("%llu", static_cast<unsigned long long>(Total(
		                                                       shown, Counter::AudioUnderruns)))}),
		    underruns > 0.0 ? BAD : GOOD);
		ImGui::EndTable();
	}
}

} // namespace

void PerformanceOverlayRecordFlip(uint32_t guest_width, uint32_t guest_height) noexcept {
	if (!Common::DebugCounters::Enabled()) {
		return;
	}
	std::scoped_lock lock(g_frame_mutex);
	g_frames.Record(Clock::now(), ReadCounters());
	g_frames.guest_width  = guest_width;
	g_frames.guest_height = guest_height;
}

void PerformanceOverlayRecordGenerated(uint32_t count) noexcept {
	if (Common::DebugCounters::Enabled()) {
		std::scoped_lock lock(g_frame_mutex);
		g_frames.generated += count;
	}
}

bool PerformanceOverlayEnabled() noexcept {
	return Common::DebugCounters::Enabled();
}

void TogglePerformanceOverlay() noexcept {
	SetOverlayEnabled(!Common::DebugCounters::Enabled());
	g_revision.fetch_add(1, std::memory_order_acq_rel);
}

void TogglePerformanceOverlayDetails() noexcept {
	if (Common::DebugCounters::Enabled()) {
		g_details.store(!g_details.load(std::memory_order_acquire), std::memory_order_release);
	} else {
		g_details.store(true, std::memory_order_release);
		SetOverlayEnabled(true);
	}
	g_revision.fetch_add(1, std::memory_order_acq_rel);
}

uint64_t PerformanceOverlayRevision() noexcept {
	return g_revision.load(std::memory_order_acquire);
}

float DrawPerformanceOverlay(const GraphicContext& graphics, vk::Extent2D extent) {
	if (!PerformanceOverlayEnabled()) {
		return 0.0f;
	}
	EnsureSampler();

	static Snapshot shown;
	static uint64_t shown_generation = 0;
	static bool     shown_details    = false;
	const auto      generation       = g_generation.load(std::memory_order_acquire);
	const bool      details          = g_details.load(std::memory_order_acquire);
	const auto      now              = Clock::now();
	if (generation != shown_generation) {
		shown            = {};
		shown_generation = generation;
	}
	if (shown.sample_time == Clock::time_point {} || now - shown.sample_time >= REFRESH_INTERVAL ||
	    details != shown_details) {
		{
			std::scoped_lock lock(g_frame_mutex);
			auto&            frames = g_frames;
			shown.history_count     = frames.count;
			for (size_t i = 0; i < frames.count; i++) {
				shown.history[i] =
				    frames.intervals_ms[(frames.next + FRAME_HISTORY - frames.count + i) %
				                        FRAME_HISTORY];
			}
			if (frames.window_start == Clock::time_point {}) {
				frames.window_start = now;
			}
			const double seconds = std::chrono::duration<double>(now - frames.window_start).count();
			shown.fps            = seconds > 0.0 ? frames.flips / seconds : 0.0;
			shown.generated_fps  = seconds > 0.0 ? frames.generated / seconds : 0.0;
			shown.frame_ms       = frames.flips > 0 ? seconds * 1000.0 / frames.flips : 0.0;
			shown.max_frame_ms   = frames.max_ms;
			shown.frame_count    = frames.flips;
			shown.recent_hitches = frames.RecentHitches(now);
			shown.last_hitch = frames.hitches[(frames.next_hitch + HITCH_HISTORY - 1) % HITCH_HISTORY];
			shown.stalled_s   = frames.last_flip == Clock::time_point {}
			                        ? 0.0
			                        : std::chrono::duration<double>(now - frames.last_flip).count();
			shown.guest_width = frames.guest_width;
			shown.guest_height  = frames.guest_height;
			frames.flips        = 0;
			frames.generated    = 0;
			frames.max_ms       = 0.0f;
			frames.window_start = now;
		}
		shown.hitch_activity = HitchActivity(shown.last_hitch);
		shown_details = details;
		if (shown.history_count > 0) {
			auto       sorted     = shown.history;
			const auto end        = sorted.begin() + shown.history_count;
			const auto percentile = sorted.begin() + shown.history_count * 99 / 100;
			std::nth_element(sorted.begin(), percentile, end);
			shown.low_fps = *percentile > 0.0f ? 1000.0 / *percentile : 0.0;
		}
		Refresh(shown, graphics, now, generation);
	}

	const float scale = std::clamp(std::min(static_cast<float>(extent.width) / 1920.0f,
	                                        static_cast<float>(extent.height) / 1080.0f),
	                               0.75f, 1.5f);
	ImGui::SetNextWindowPos({static_cast<float>(extent.width) - 12.0f * scale, 12.0f * scale},
	                        ImGuiCond_Always, {1.0f, 0.0f});
	ImGui::SetNextWindowBgAlpha(details ? 0.82f : 0.72f);
	constexpr ImGuiWindowFlags FLAGS =
	    ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
	    ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
	    ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoBringToFrontOnFocus |
	    ImGuiWindowFlags_AlwaysAutoResize;
	ImGui::PushFont(nullptr, (details ? 13.0f : 15.0f) * scale);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f * scale);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {10.0f * scale, 8.0f * scale});
	ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {8.0f * scale, 2.0f * scale});
	ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, {4.0f * scale, 1.0f * scale});
	if (ImGui::Begin("##kyty_performance_overlay", nullptr, FLAGS)) {
		if (shown.fps > 0.0 && Config::FrameGenerationEnabled()) {
			ImGui::TextColored(Color(FrameTimeColor(shown.frame_ms)),
			                   "%s",
			                   Translate("performance.generated_fps",
			                             {Fmt("%.1f", shown.fps),
			                              Fmt("%.1f", shown.fps + shown.generated_fps),
			                              Fmt("%.1f", shown.frame_ms)})
			                       .c_str());
		} else if (shown.fps > 0.0) {
			ImGui::TextColored(Color(FrameTimeColor(shown.frame_ms)), "%.1f FPS   %.1f ms",
			                   shown.fps, shown.frame_ms);
		} else if (shown.stalled_s >= 1.0) {
			ImGui::TextColored(
			    Color(BAD), "%s",
			    Translate("performance.no_frames", {Fmt("%.0f", shown.stalled_s)}).c_str());
		} else {
			ImGui::TextDisabled("%s", Translate("performance.waiting_for_frames"));
		}
		DrawFrameGraph(shown.history, shown.history_count, (details ? 330.0f : 260.0f) * scale,
		               46.0f * scale);
		if (details) {
			// Three columns keep the detailed panel within a 720p window.
			if (ImGui::BeginTable("##details", 3, TABLE_FLAGS)) {
				ImGui::TableNextRow();
				ImGui::TableNextColumn();
				DrawFramesAndCpu(shown, extent);
				ImGui::TableNextColumn();
				DrawGpu(shown, graphics);
				ImGui::TableNextColumn();
				DrawMemoryAndIo(shown);
				ImGui::EndTable();
			}
		} else {
			DrawCompact(shown);
		}
#if defined(__APPLE__)
		constexpr std::string_view DETAILS_KEY = "Cmd+Shift+P";
		constexpr std::string_view HIDE_KEY    = "Cmd+P";
#else
		constexpr std::string_view DETAILS_KEY = "Shift+F2";
		constexpr std::string_view HIDE_KEY    = "F2";
#endif
		ImGui::TextDisabled(
		    "%s", Translate(details ? "performance.keys_compact" : "performance.keys_details",
			                {DETAILS_KEY, HIDE_KEY})
		              .c_str());
	}
	const float bottom = ImGui::GetWindowPos().y + ImGui::GetWindowSize().y;
	ImGui::End();
	ImGui::PopStyleVar(4);
	ImGui::PopFont();
	return bottom;
}

} // namespace Libs::Graphics
