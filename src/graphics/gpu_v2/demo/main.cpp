// Runs the V2 renderer on made-up work of the size of a frame of Ghost of Yotei, on a real card and without
// the game, and checks what comes out. Ends with 0 only if every check passed.

#include "graphics/gpu_v2/exec/gpuV2Backend.h"
#include "graphics/gpu_v2/public/guestMemory.h"
#include "graphics/gpu_v2/trace/traceReplay.h"
#include "graphics/gpu_v2/vmem/logFaultProfile.h"
#include "graphics/gpu_v2/vmem/osGuestMemory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace Kyty::GpuV2;

constexpr uint64_t KIB          = 1024;
constexpr uint64_t MIB          = 1024 * KIB;
constexpr uint64_t PAGE         = FakeGuestMemory::PAGE_SIZE_BYTES;
constexpr uint32_t WARMUP_FRAME = 5; // Frames before the numbers count.

struct Options {
	uint32_t                          frames   = 30;
	std::string                       workload = "all";
	std::optional<PushDescriptorMode> push;
	std::optional<bool>               async;
	std::optional<bool>               ring;
	bool                              pool = false; // Descriptor pools instead of push descriptors.
	std::string                       trace;
	std::string                       vmem_log;
	uint32_t                          trace_skip = 1;
	uint32_t                          block_mb   = 16;
	bool                              validation = false;
};

// ---------------------------------------------------------------------------------------------------------
// Checks

int                   g_failed = 0;
std::atomic<uint64_t> g_progress {0};

void Check(bool ok, const std::string& text) {
	fmt::print("  [{}] {}\n", ok ? "PASS" : "FAIL", text);
	g_failed += ok ? 0 : 1;
}

// A deadlock cannot report itself.
class Watchdog final {
public:
	Watchdog()
	    : m_thread([](const std::stop_token& stop) {
		      uint64_t seen  = g_progress;
		      auto     since = std::chrono::steady_clock::now();
		      while (!stop.stop_requested()) {
			      std::this_thread::sleep_for(std::chrono::milliseconds(100));
			      const uint64_t now = g_progress;
			      if (now != seen) {
				      seen  = now;
				      since = std::chrono::steady_clock::now();
			      } else if (std::chrono::steady_clock::now() - since > std::chrono::seconds(30)) {
				      fmt::print("  [FAIL] no frame ended for 30 s: deadlock\n");
				      std::fflush(stdout);
				      std::_Exit(2);
			      }
		      }
	      }) {}

private:
	std::jthread m_thread;
};

// ---------------------------------------------------------------------------------------------------------
// A guest with a backend

class Guest final {
public:
	bool Start(const GpuV2Config& config) {
		std::string err;
		if (!m_backend.Initialize(config, m_memory, &err)) {
			fmt::print("  cannot start the backend: {}\n", err);
			return false;
		}
		m_memory.SetFaultHandler([this](uint64_t vaddr, uint64_t size, bool is_write) {
			if (is_write) {
				m_backend.NotifyCpuWriteFault({vaddr, size});
				return;
			}
			// A page opens only when nothing of it is missing.
			const uint64_t       begin = vaddr & ~(PAGE - 1);
			const uint64_t       end   = (vaddr + size + PAGE - 1) & ~(PAGE - 1);
			std::vector<uint8_t> bytes(end - begin);
			m_backend.RequestReadback(begin, bytes.data(), static_cast<uint32_t>(bytes.size()), nullptr);
		});
		return true;
	}

	GpuV2Backend&    Backend() { return m_backend; }
	FakeGuestMemory& Memory() { return m_memory; }

	// The recording thread can close a page again between the fault and the access, and then it faults anew.
	bool Store(uint64_t address, const void* src, uint64_t size) {
		for (int i = 0; i < 1000; ++i) {
			if (m_memory.GuestWrite(address, src, size)) {
				return true;
			}
		}
		return false;
	}
	bool Load(uint64_t address, void* dst, uint64_t size) {
		for (int i = 0; i < 1000; ++i) {
			if (m_memory.GuestRead(address, dst, size)) {
				return true;
			}
		}
		return false;
	}
	bool     Store32(uint64_t address, uint32_t value) { return Store(address, &value, sizeof(value)); }
	uint32_t Load32(uint64_t address) {
		uint32_t value = 0xDEADDEADu;
		return Load(address, &value, sizeof(value)) ? value : 0xDEADDEADu;
	}

	// One word, as the game reads a counter or a label.
	ReadbackResult Readback32(uint64_t address, uint32_t& value) {
		ReadbackResult result;
		m_backend.RequestReadback(address, &value, sizeof(value), &result);
		return result;
	}

private:
	FakeGuestMemory m_memory;
	GpuV2Backend    m_backend; // Goes first, as it uses the memory.
};

GpuV2Config MakeConfig(const Options& options) {
	GpuV2Config config;
	config.device_block_mb      = options.block_mb;
	config.enable_validation    = options.validation;
	config.push_descriptor_mode = options.push.value_or(PushDescriptorMode::Incremental);
	config.async_compute        = options.async.value_or(true);
	config.scalar_publish_ring  = options.ring.value_or(true);
	config.force_descriptor_pool = options.pool;
	config.gpu_profile_groups    = true; // The demo reports the card's times.
	return config;
}

DispatchDesc MakeDispatch(uint64_t pass, GuestRange out, uint32_t value, uint32_t iters, uint32_t groups = 1) {
	DispatchDesc desc;
	desc.pass_id      = pass;
	desc.shader_hash  = 0xC0;
	desc.group_x      = groups;
	desc.buffer_count = 1;
	desc.buffers[0]   = {.guest_address = out.address, .size = out.size, .binding = 0, .writable = true};
	SetConstants(desc, ComputeConstants {.value = value, .work_iters = iters});
	return desc;
}

DrawDesc MakeDraw(uint64_t pass, GuestRange colors, uint32_t color_index, float extent) {
	DrawDesc desc;
	desc.pass_id      = pass;
	desc.shader_hash  = 0xD0;
	desc.vertex_count = 3;
	desc.buffer_count = 1;
	desc.buffers[0]   = {.guest_address = colors.address, .size = colors.size, .binding = 0};
	SetConstants(desc, DrawConstants {.extent = extent, .color_index = color_index});
	return desc;
}

// The averages and sums of the frames between two moments.
BackendStats Since(const BackendStats& from, const BackendStats& to) {
	BackendStats stats = to;
	stats.frames       = to.frames - from.frames;
	const double f0    = static_cast<double>(from.frames);
	const double f1    = static_cast<double>(to.frames);
	const double n     = std::max(f1 - f0, 1.0);
	const auto   mean  = [&](double BackendStats::*field) {
		stats.*field = (to.*field * f1 - from.*field * f0) / n;
	};
	mean(&BackendStats::avg_frame_ms);
	mean(&BackendStats::stage_a_ms);
	mean(&BackendStats::stage_b_ms);
	mean(&BackendStats::gpu_graphics_busy_ms);
	mean(&BackendStats::gpu_async_busy_ms);
	mean(&BackendStats::gpu_overlap_ms);
	mean(&BackendStats::gpu_union_busy_ms);
	mean(&BackendStats::gpu_idle_gap_ms);
	// It is an average of packets, and every frame has about as many.
	mean(&BackendStats::handover_avg_us);
	const auto diff = [&](uint64_t BackendStats::*field) { stats.*field = to.*field - from.*field; };
	diff(&BackendStats::draws);
	diff(&BackendStats::dispatches);
	diff(&BackendStats::async_dispatches);
	diff(&BackendStats::push_full_count);
	diff(&BackendStats::push_incremental_count);
	diff(&BackendStats::push_skipped_bindings);
	diff(&BackendStats::descriptor_pool_binds);
	for (size_t i = 0; i < stats.cpu_stages.size(); ++i) {
		const auto& a     = from.cpu_stages[i];
		const auto& b     = to.cpu_stages[i];
		auto&       stage = stats.cpu_stages[i]; // The maximum stays that of all frames.
		stage.samples     = b.samples - a.samples;
		stage.avg_ns      = (b.avg_ns * static_cast<double>(b.samples) - a.avg_ns * static_cast<double>(a.samples)) /
		               static_cast<double>(std::max<uint64_t>(stage.samples, 1));
		stage.est_ms_per_frame = std::max((b.est_ms_per_frame * f1 - a.est_ms_per_frame * f0) / n, 0.0);
	}
	return stats;
}

// Everything that must hold after any run.
void CheckHealth(Guest& guest, const BackendStats& stats, const std::string& name) {
	const auto& backend = guest.Backend();
	Check(backend.FailedOps() == 0, fmt::format("{}: no failed command ({})", name, backend.FailedOps()));
	Check(stats.runtime_vk_allocs == 0,
	      fmt::format("{}: no vkAllocateMemory after the warmup ({}, {} before)", name,
	                  stats.runtime_vk_allocs, stats.warmup_vk_allocs));
	if (backend.ValidationActive()) {
		Check(backend.ValidationErrors() == 0,
		      fmt::format("{}: no validation error ({})", name, backend.ValidationErrors()));
	}
}

// ---------------------------------------------------------------------------------------------------------
// heavy: the number of commands of a real frame, to measure what one costs on the CPU

constexpr uint32_t HEAVY_BATCHES    = 5;
constexpr uint32_t HEAVY_DRAWS      = 500; // In a batch: 2,500 in a frame.
constexpr uint32_t HEAVY_DISPATCHES = 700; // 3,500 in a frame.
constexpr uint32_t HEAVY_OPS        = HEAVY_BATCHES * (HEAVY_DRAWS + HEAVY_DISPATCHES);
constexpr uint32_t HEAVY_IMAGES     = 64;

struct HeavyMode {
	const char*        name = "";
	PushDescriptorMode push = PushDescriptorMode::Off;
	bool               pool = false;
};

struct HeavyRun {
	BackendStats stats;
	double       wait_ms = 0.0; // Of Stage B for the card, in a frame.
	bool         right = false;
};

std::optional<HeavyRun> RunHeavy(const Options& options, const HeavyMode& mode) {
	constexpr uint64_t SLICE    = 256; // Constants of one command.
	constexpr uint64_t DATA     = (HEAVY_OPS * SLICE + 64 * KIB - 1) / (64 * KIB) * (64 * KIB);
	constexpr uint32_t COPIES   = 4;   // Of the constants, as the card still reads those of earlier frames.
	constexpr uint64_t DATA_AT  = 0x1000'0000;
	constexpr uint64_t OUT_AT   = 0x2000'0000;
	constexpr uint32_t OUTPUTS  = HEAVY_BATCHES * HEAVY_DISPATCHES;
	constexpr uint64_t OUT_STEP = 16;

	auto config                 = MakeConfig(options);
	config.push_descriptor_mode = mode.push;
	config.force_descriptor_pool = mode.pool;
	Guest guest;
	guest.Memory().MapRegion(DATA_AT, DATA * COPIES);
	guest.Memory().MapRegion(OUT_AT, OUTPUTS * OUT_STEP);
	if (!guest.Start(config)) {
		return std::nullopt;
	}
	auto&                 backend = guest.Backend();
	std::vector<uint32_t> data(DATA / 4);
	BackendStats          before;
	double                waited = 0.0;
	const uint32_t        frames = WARMUP_FRAME + options.frames;
	const auto            value  = [](uint32_t frame, uint32_t index) { return frame * 100'000u + index; };
	bool                  taken  = true;

	for (uint32_t frame = 0; frame < frames; ++frame) {
		if (frame == WARMUP_FRAME) {
			backend.WaitIdle(); // So that the card's times are of the same frames.
			before = backend.GetStats();
			waited = backend.GpuWaitMs();
		}
		const uint64_t base = DATA_AT + frame % COPIES * DATA;
		for (uint32_t op = 0; op < HEAVY_OPS; ++op) {
			data[op * SLICE / 4] = 0xFF000000u | (frame * 7919u + op);
		}
		taken &= guest.Store(base, data.data(), DATA);

		backend.BeginFrame(frame);
		taken &= backend.SubmitUpload({.range = {base, DATA}});
		uint32_t op       = 0;
		uint32_t output   = 0;
		uint32_t textures = 0;
		// 12 of 25 commands use the images of the one before: 48%.
		const auto next_textures = [&] { textures += op * 12u % 25u < 12u ? 0u : 1u; };
		for (uint32_t batch = 0; batch < HEAVY_BATCHES; ++batch) {
			for (uint32_t i = 0; i < HEAVY_DRAWS; ++i, ++op) {
				next_textures();
				auto draw        = MakeDraw(100 + batch, {base + op * SLICE, SLICE}, 0, 0.04f);
				draw.image_count = VkExecutor::DRAW_IMAGES;
				for (uint32_t slot = 0; slot < draw.image_count; ++slot) {
					draw.images[slot] = {.image_id   = 1 + (textures * 5u + slot) % HEAVY_IMAGES,
					                     .binding    = slot + 1,
					                     .sampler_id = slot};
				}
				taken &= backend.SubmitDraw(draw);
			}
			for (uint32_t i = 0; i < HEAVY_DISPATCHES; ++i, ++op, ++output) {
				next_textures();
				auto dispatch         = MakeDispatch(200 + batch, {OUT_AT + output * OUT_STEP, OUT_STEP},
				                                     value(frame, output), 8);
				dispatch.buffer_count = 2;
				dispatch.buffers[1] = {.guest_address = base + op * SLICE, .size = SLICE, .binding = 1};
				dispatch.image_count = 1;
				dispatch.images[0]   = {.image_id = 1 + textures * 5u % HEAVY_IMAGES,
				                        .binding  = VkExecutor::DISPATCH_IMAGE};
				taken &= backend.SubmitDispatch(dispatch);
			}
		}
		backend.EndFrame();
		++g_progress;
	}
	backend.WaitIdle();
	HeavyRun run {.stats = Since(before, backend.GetStats()), .right = taken};
	run.wait_ms = (backend.GpuWaitMs() - waited) / options.frames;
	Check(backend.UsesDescriptorPools() == mode.pool,
	      fmt::format("heavy {}: the descriptors come from {}", mode.name, mode.pool ? "pools" : "pushes"));
	for (uint32_t output = 0; output < OUTPUTS; output += 97) {
		run.right &= guest.Load32(OUT_AT + output * OUT_STEP) == value(frames - 1, output);
	}
	Check(run.right, fmt::format("heavy {}: every command was taken and the results are right", mode.name));
	CheckHealth(guest, run.stats, fmt::format("heavy {}", mode.name));
	return run;
}

// Of the sampled commands, as if all had cost the same. The rest of Stage B is work once in a frame.
void PrintStages(const std::vector<std::pair<HeavyMode, HeavyRun>>& rows) {
	constexpr std::array<const char*, CPU_STAGE_COUNT> STAGES {"clean lookup", "upload",      "barriers",
	                                                           "descriptors",  "constants", "record"};
	fmt::print("\n  {:<22}", "stage B, ms in a frame");
	for (const char* stage: STAGES) {
		fmt::print(" {:>18}", stage);
	}
	fmt::print(" {:>8}\n", "sum");
	for (const auto& [mode, run]: rows) {
		double sum = 0.0;
		fmt::print("  {:<22}", mode.name);
		for (const auto& stage: run.stats.cpu_stages) {
			fmt::print(" {:>18}", fmt::format("{:.3f} ({:.0f} ns)", stage.est_ms_per_frame, stage.avg_ns));
			sum += stage.est_ms_per_frame;
		}
		fmt::print(" {:>8.3f}\n", sum);
	}
	fmt::print("\n");
}

void Heavy(const Options& options) {
	fmt::print("\nheavy: {} draws and {} dispatches in a frame, 48% with the images of the one before\n",
	           HEAVY_BATCHES * HEAVY_DRAWS, HEAVY_BATCHES * HEAVY_DISPATCHES);
	std::vector<HeavyMode> modes {{"off", PushDescriptorMode::Off},
	                              {"incremental", PushDescriptorMode::Incremental},
	                              {"verify", PushDescriptorMode::Verify},
	                              {"pool", PushDescriptorMode::Off, true}};
	if (options.pool) {
		modes = {modes.back()};
	} else if (options.push) {
		std::erase_if(modes, [&](const HeavyMode& mode) { return mode.pool || mode.push != *options.push; });
	}
	std::vector<std::pair<HeavyMode, HeavyRun>> rows;
	for (const auto& mode: modes) {
		auto run = RunHeavy(options, mode);
		if (!run) {
			Check(false, "heavy: the backend starts");
			return;
		}
		rows.emplace_back(mode, std::move(*run));
	}
	fmt::print("  {:<12} {:>9} {:>9} {:>9} {:>12} {:>9} {:>9} {:>14} {:>11}\n", "descriptors", "stage A", "stage B",
	           "B waits", "handover us", "GPU busy", "frame ms", "skipped/frame", "mismatches");
	for (const auto& [mode, run]: rows) {
		const auto& stats = run.stats;
		fmt::print("  {:<12} {:>9.3f} {:>9.3f} {:>9.3f} {:>12.1f} {:>9.3f} {:>9.3f} {:>14} {:>11}\n", mode.name,
		           stats.stage_a_ms, stats.stage_b_ms, run.wait_ms, stats.handover_avg_us, stats.gpu_union_busy_ms,
		           stats.avg_frame_ms, stats.push_skipped_bindings / std::max<uint64_t>(stats.frames, 1),
		           stats.push_verify_mismatches);
	}
	PrintStages(rows);
	for (const auto& [mode, run]: rows) {
		const auto&    stats    = run.stats;
		const uint64_t commands = uint64_t {HEAVY_OPS} * options.frames;
		if (mode.pool) {
			Check(stats.descriptor_pool_binds == commands,
			      fmt::format("heavy pool: a set for every command ({})", stats.descriptor_pool_binds));
			continue;
		}
		Check(stats.descriptor_pool_binds == 0, fmt::format("heavy {}: no set from a pool", mode.name));
		if (mode.push == PushDescriptorMode::Off) {
			Check(stats.push_skipped_bindings == 0, "heavy off: nothing was left out");
		} else {
			Check(stats.push_skipped_bindings != 0,
			      fmt::format("heavy {}: bindings were left out", mode.name));
		}
		if (mode.push == PushDescriptorMode::Verify) {
			Check(stats.push_verify_mismatches == 0,
			      fmt::format("heavy verify: 0 mismatches in {} pushes",
			                  stats.push_full_count + stats.push_incremental_count));
		}
	}
}

// ---------------------------------------------------------------------------------------------------------
// async: compute passes that leave most of the card idle, beside a graphics pass

constexpr uint32_t ASYNC_PASSES = 4;

struct AsyncLoad {
	uint32_t instances = 40;     // Full-screen triangles of the graphics pass.
	uint32_t iters     = 20'000; // Of each compute pass.
};

struct AsyncRun {
	BackendStats stats;
	bool         has_queue = false;
};

std::optional<AsyncRun> RunAsync(const Options& options, bool async, const AsyncLoad& load, uint32_t frames,
                                 bool check) {
	constexpr uint64_t AT     = 0x3000'0000;
	constexpr uint64_t COLORS = AT;
	constexpr uint64_t OUT    = AT + 64 * KIB;
	constexpr uint32_t COPIES = 3; // The graphics pass reads what the frame before computed.
	const auto         output = [](uint32_t frame, uint32_t pass) {
		return OUT + frame % COPIES * PAGE + pass * uint64_t {256};
	};

	auto config          = MakeConfig(options);
	config.async_compute = async;
	Guest guest;
	guest.Memory().MapRegion(AT, 128 * KIB);
	if (!guest.Start(config)) {
		return std::nullopt;
	}
	auto& backend = guest.Backend();
	guest.Store32(COLORS, 0xFF336699u);

	BackendStats before;
	bool         taken = true;
	for (uint32_t frame = 0; frame < WARMUP_FRAME + frames; ++frame) {
		if (frame == WARMUP_FRAME) {
			backend.WaitIdle(); // So that the card's times are of the same frames.
			before = backend.GetStats();
		}
		backend.BeginFrame(frame);
		if (frame != 0) {
			taken &= backend.SubmitDraw(MakeDraw(1, {output(frame - 1, 0), 16}, 0, 0.1f));
		}
		auto draw           = MakeDraw(2, {COLORS, 16}, 0, 1.0f);
		draw.instance_count = load.instances;
		draw.image_count    = VkExecutor::DRAW_IMAGES;
		for (uint32_t slot = 0; slot < draw.image_count; ++slot) {
			draw.images[slot] = {.image_id = slot + 1, .binding = slot + 1};
		}
		taken &= backend.SubmitDraw(draw);
		for (uint32_t pass = 0; pass < ASYNC_PASSES; ++pass) {
			auto dispatch = MakeDispatch(10 + pass, {output(frame, pass), 16}, frame * 10 + pass, load.iters, 8);
			dispatch.async_eligible = true;
			taken &= backend.SubmitDispatch(dispatch);
		}
		backend.EndFrame();
		++g_progress;
	}
	backend.WaitIdle();
	AsyncRun run {.stats = Since(before, backend.GetStats()), .has_queue = backend.HasAsyncCompute()};
	if (check) {
		const uint32_t last = WARMUP_FRAME + frames - 1;
		for (uint32_t pass = 0; pass < ASYNC_PASSES; ++pass) {
			taken &= guest.Load32(output(last, pass)) == last * 10 + pass;
		}
		const std::string name = async ? "async on" : "async off";
		Check(taken, name + ": every command was taken and the results are right");
		CheckHealth(guest, run.stats, name);
	}
	return run;
}

void Async(const Options& options) {
	fmt::print("\nasync: a graphics pass and {} long narrow compute passes in a frame\n", ASYNC_PASSES);
	// Cards differ, so a short run finds how much work makes 4 ms of graphics and 1 ms for each compute pass.
	AsyncLoad  load;
	const auto probe = RunAsync(options, false, load, 8, false);
	if (!probe) {
		Check(false, "async: the backend starts");
		return;
	}
	double graphics_us = 0.0;
	double compute_us  = 0.0;
	for (const auto& pass: probe->stats.top_passes) {
		if (pass.pass_id == 2) {
			graphics_us = pass.avg_us;
		} else if (pass.pass_id >= 10) {
			compute_us = std::max(compute_us, pass.avg_us);
		}
	}
	const auto scale = [](uint32_t amount, double us, double target_us, uint32_t most) {
		return us > 0.0 ? static_cast<uint32_t>(
		                      std::clamp(amount * target_us / us, 1.0, static_cast<double>(most)))
		                : amount;
	};
	load.instances = scale(load.instances, graphics_us, 4000.0, 4000);
	load.iters     = scale(load.iters, compute_us, 1000.0, 2'000'000);
	fmt::print("  load: {} full-screen triangles, {} rounds in each compute pass\n", load.instances, load.iters);

	std::vector<bool> modes {false, true};
	if (options.async) {
		modes = {*options.async};
	}
	std::vector<std::pair<bool, AsyncRun>> rows;
	for (const bool async: modes) {
		auto run = RunAsync(options, async, load, options.frames, true);
		if (!run) {
			Check(false, "async: the backend starts");
			return;
		}
		rows.emplace_back(async, std::move(*run));
	}
	fmt::print("  {:<8} {:>12} {:>10} {:>10} {:>10} {:>10} {:>10}\n", "async", "graphics ms", "async ms",
	           "overlap", "busy ms", "idle ms", "frame ms");
	for (const auto& [async, run]: rows) {
		const auto& stats = run.stats;
		fmt::print("  {:<8} {:>12.3f} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f}\n", async ? "on" : "off",
		           stats.gpu_graphics_busy_ms, stats.gpu_async_busy_ms, stats.gpu_overlap_ms,
		           stats.gpu_union_busy_ms, stats.gpu_idle_gap_ms, stats.avg_frame_ms);
	}
	for (const auto& [async, run]: rows) {
		if (!async) {
			Check(run.stats.async_dispatches == 0, "async off: nothing ran on the compute queue");
		} else if (!run.has_queue) {
			fmt::print("  [SKIP] this card has no compute queue of its own\n");
		} else {
			Check(run.stats.async_dispatches == uint64_t {options.frames} * ASYNC_PASSES,
			      "async on: every compute pass ran on the compute queue");
			Check(run.stats.gpu_overlap_ms > 0.1,
			      fmt::format("async on: both queues worked at once for {:.3f} ms of a frame",
			                  run.stats.gpu_overlap_ms));
		}
	}
	if (rows.size() == 2 && rows[1].second.has_queue) {
		const double off = rows[0].second.stats.gpu_union_busy_ms;
		const double on  = rows[1].second.stats.gpu_union_busy_ms;
		fmt::print("  The card is busy {:.3f} ms less in a frame ({:.1f}%).\n", off - on,
		           off > 0.0 ? (off - on) / off * 100.0 : 0.0);
	}
}

// ---------------------------------------------------------------------------------------------------------
// coherence: what the guest reads must be what a PS5 would show it

constexpr uint32_t COUNTERS = 8;

struct CoherenceRun {
	BackendStats stats;
	uint64_t     stale      = 0; // Wrong values of counters.
	uint64_t     leaks      = 0; // Wrong bytes beside or under a store.
	uint64_t     images     = 0; // Wrong texels.
	uint64_t     remaps     = 0; // Old bytes in memory that was mapped anew.
	uint64_t     untaken    = 0;
	uint64_t     late_reads = 0;
	uint64_t     late_hits  = 0;
	double       late_us    = 0.0;
	double       late_max   = 0.0;
	double       now_us     = 0.0; // Of reads in the frame of the write.
	uint64_t     now_reads  = 0;
	uint64_t     faults     = 0;
};

std::optional<CoherenceRun> RunCoherence(const Options& options, bool ring) {
	constexpr uint64_t COUNTER_AT = 0x4000'0000;
	constexpr uint64_t MIXED_AT   = 0x4100'0000;
	constexpr uint64_t IMAGE_AT   = 0x4200'0400; // Begins and ends inside a page.
	constexpr uint64_t UNREAD_AT  = 0x4300'0400;
	constexpr uint64_t REMAP_AT   = 0x4400'0000;
	constexpr uint64_t WORK_AT    = 0x4500'0000;
	constexpr uint32_t REMAP_EACH = 8; // Frames.
	const auto counter = [](uint32_t i) { return COUNTER_AT + 0x100 + i * uint64_t {64}; };

	auto config                = MakeConfig(options);
	config.scalar_publish_ring = ring;
	Guest guest;
	auto& memory = guest.Memory();
	memory.MapRegion(COUNTER_AT, PAGE);
	memory.MapRegion(MIXED_AT, 2 * PAGE);
	memory.MapRegion(IMAGE_AT, VkExecutor::IMAGE_BYTES);
	memory.MapRegion(UNREAD_AT, VkExecutor::IMAGE_BYTES);
	memory.MapRegion(REMAP_AT, PAGE);
	memory.MapRegion(WORK_AT, PAGE);
	if (!guest.Start(config)) {
		return std::nullopt;
	}
	auto&        backend = guest.Backend();
	CoherenceRun run;
	const auto   taken = [&](bool ok) { run.untaken += ok ? 0 : 1; };
	const auto   write = [&](uint64_t address, uint32_t value, bool publish) {
		auto dispatch = MakeDispatch(1, {address, 4}, value, 4);
		if (publish) {
			dispatch.scalar_publish_addr  = address;
			dispatch.scalar_publish_width = 4;
		}
		taken(backend.SubmitDispatch(dispatch));
	};
	std::vector<uint32_t> texels(VkExecutor::IMAGE_BYTES / 4);

	for (uint32_t frame = 0; frame < WARMUP_FRAME + options.frames; ++frame) {
		const uint32_t tag = frame * 1000u;
		backend.BeginFrame(frame);

		// The counters of the frame before, as the game does it for occlusion and streaming.
		for (uint32_t i = 0; frame != 0 && i < COUNTERS; ++i) {
			uint32_t   value  = 0;
			const auto result = guest.Readback32(counter(i), value);
			run.stale += result.ok && value == tag - 1000u + 500u + i ? 0 : 1;
			if (frame >= WARMUP_FRAME) {
				run.late_reads++;
				run.late_hits += result.from_scalar_ring ? 1 : 0;
				run.late_us += result.wait_us;
				run.late_max = std::max(run.late_max, result.wait_us);
			}
		}

		// Two writes of each counter. Only the second may ever be seen.
		for (uint32_t i = 0; i < COUNTERS; ++i) {
			write(counter(i), tag + i, true);
			write(counter(i), tag + 500u + i, true);
		}

		// A store in a page where the GPU wrote other bytes, and the GPU reading what was stored.
		write(MIXED_AT + 0x200, tag + 1, false);
		const uint32_t stored = 0xFF000000u | (tag + 2);
		taken(guest.Store32(MIXED_AT + 0x300, stored));
		run.leaks += guest.Load32(MIXED_AT + 0x200) == tag + 1 ? 0 : 1;
		run.leaks += guest.Load32(MIXED_AT + 0x300) == stored ? 0 : 1;

		// A store on what the GPU wrote just before.
		write(MIXED_AT + PAGE + 0x40, tag + 3, true);
		taken(guest.Store32(MIXED_AT + PAGE + 0x40, tag + 4));
		uint32_t   value  = 0;
		const auto result = guest.Readback32(MIXED_AT + PAGE + 0x40, value);
		run.stale += result.ok && value == tag + 4 ? 0 : 1;

		// The image gets the stored colour. The guest reads the one, and never the other.
		for (const uint64_t at: {IMAGE_AT, UNREAD_AT}) {
			auto draw        = MakeDraw(2, {MIXED_AT + 0x300, 4}, 0, 1.0f);
			draw.image_count = 1;
			draw.images[0]   = {.image_id = at, .guest_address = at, .writable = true};
			taken(backend.SubmitDraw(draw));
			backend.ArmLazyLinearImage(at, {at, VkExecutor::IMAGE_BYTES});
		}
		if (frame % 2 == 0) {
			taken(guest.Load(IMAGE_AT, texels.data(), VkExecutor::IMAGE_BYTES));
			run.images += static_cast<uint64_t>(
			    std::ranges::count_if(texels, [&](uint32_t texel) { return texel != stored; }));
		}

		// Memory that goes away with a GPU write in flight.
		write(REMAP_AT + 0x80, tag + 5, true);
		if (frame % REMAP_EACH == REMAP_EACH - 1) {
			backend.NotifyUnmap({REMAP_AT, PAGE});
			taken(memory.UnmapRegion(REMAP_AT) && memory.MapRegion(REMAP_AT, PAGE));
			const auto fresh = guest.Readback32(REMAP_AT + 0x80, value);
			run.remaps += fresh.ok && value == 0 ? 0 : 1;
			write(REMAP_AT + 0x80, tag + 6, true);
			const auto again = guest.Readback32(REMAP_AT + 0x80, value);
			run.remaps += again.ok && value == tag + 6 ? 0 : 1;
		}

		// Read in the frame of its write, so the card has to be waited for.
		write(COUNTER_AT + 0x800, tag + 7, true);
		const auto now = guest.Readback32(COUNTER_AT + 0x800, value);
		run.stale += now.ok && value == tag + 7 ? 0 : 1;
		if (frame >= WARMUP_FRAME) {
			run.now_us += now.wait_us;
			run.now_reads++;
		}

		// Other work of the frame, which a readback on demand must not have to wait for.
		taken(backend.SubmitDispatch(MakeDispatch(3, {WORK_AT, 16}, frame, 40'000, 8)));
		backend.EndFrame();
		++g_progress;
	}
	backend.WaitIdle();
	run.stats  = backend.GetStats();
	run.faults = memory.fault_reads + memory.fault_writes;
	const std::string name = ring ? "coherence ring on" : "coherence ring off";
	Check(run.untaken == 0, fmt::format("{}: every command and access was taken ({} not)", name, run.untaken));
	Check(run.stale == 0, fmt::format("{}: 0 stale reads ({})", name, run.stale));
	Check(run.leaks == 0, fmt::format("{}: 0 mixed-page leaks ({})", name, run.leaks));
	Check(run.images == 0, fmt::format("{}: 0 wrong texels in linear images ({})", name, run.images));
	Check(run.remaps == 0, fmt::format("{}: 0 old bytes after a remap ({})", name, run.remaps));
	CheckHealth(guest, run.stats, name);
	return run;
}

void Coherence(const Options& options) {
	fmt::print("\ncoherence: two writes of {} counters, stores beside and on GPU bytes, remaps, linear images\n",
	           COUNTERS);
	std::vector<bool> modes {false, true};
	if (options.ring) {
		modes = {*options.ring};
	}
	std::vector<std::pair<bool, CoherenceRun>> rows;
	for (const bool ring: modes) {
		auto run = RunCoherence(options, ring);
		if (!run) {
			Check(false, "coherence: the backend starts");
			return;
		}
		rows.emplace_back(ring, std::move(*run));
	}
	const auto average = [](double sum, uint64_t count) {
		return count != 0 ? sum / static_cast<double>(count) : 0.0;
	};
	fmt::print("  {:<6} {:>14} {:>9} {:>12} {:>10} {:>9} {:>9} {:>8}\n", "ring", "next frame us", "max us",
	           "at once us", "hit rate", "on demand", "promoted", "faults");
	for (const auto& [ring, run]: rows) {
		fmt::print("  {:<6} {:>14.2f} {:>9.2f} {:>12.2f} {:>9.1f}% {:>9} {:>9} {:>8}\n", ring ? "on" : "off",
		           average(run.late_us, run.late_reads), run.late_max, average(run.now_us, run.now_reads),
		           average(static_cast<double>(run.late_hits) * 100.0, run.late_reads),
		           run.stats.readback_demand_count, run.stats.readback_lazy_promotions, run.faults);
	}
	for (const auto& [ring, run]: rows) {
		if (ring) {
			Check(run.late_hits == run.late_reads, "coherence ring on: every counter came from the ring");
		} else {
			Check(run.stats.readback_scalar_ring_hits == 0, "coherence ring off: the ring was not used");
		}
		Check(run.stats.readback_lazy_promotions == 1,
		      "coherence: only the image that the guest reads was promoted");
	}
}

// ---------------------------------------------------------------------------------------------------------
// vram: buffers and images that come and go, as with streaming

void Vram(const Options& options) {
	constexpr uint64_t AT        = 0x5000'0000;
	constexpr uint32_t REGIONS   = 8; // New ones in each frame.
	constexpr uint32_t LIFE      = 2; // Frames until they are unmapped.
	constexpr uint32_t PLACES    = 4; // Address ranges, used in turn.
	constexpr uint64_t PLACE     = 64 * MIB;
	constexpr uint32_t BUDGET_MB = 160;
	fmt::print("\nvram: {} new buffers and images in a frame, gone {} frames later, {} MiB budget\n", REGIONS,
	           LIFE, BUDGET_MB);

	auto config           = MakeConfig(options);
	config.vram_budget_mb = BUDGET_MB;
	Guest guest;
	if (!guest.Start(config)) {
		Check(false, "vram: the backend starts");
		return;
	}
	auto&      backend = guest.Backend();
	auto&      memory  = guest.Memory();
	const auto address = [](uint32_t frame, uint32_t i) { return AT + frame % PLACES * PLACE + i * 4 * MIB; };
	const auto size    = [](uint32_t frame, uint32_t i) {
		return 128 * KIB + (frame * 5 + i * 3) % 12 * (64 * KIB); // Always under half a slab of 4 MiB.
	};
	const auto value = [](uint32_t frame, uint32_t i) { return frame * 100 + i + 1; };
	uint64_t   wrong = 0;

	for (uint32_t frame = 0; frame < WARMUP_FRAME + options.frames; ++frame) {
		backend.BeginFrame(frame);
		for (uint32_t i = 0; frame >= LIFE && i < REGIONS; ++i) {
			const uint32_t old = frame - LIFE;
			const uint64_t at  = address(old, i);
			wrong += i != frame % REGIONS || guest.Load32(at + size(old, i) - 16) == value(old, i) ? 0 : 1;
			backend.NotifyUnmap({at, size(old, i)});
			wrong += memory.UnmapRegion(at) ? 0 : 1;
		}
		for (uint32_t i = 0; i < REGIONS; ++i) {
			const uint64_t at    = address(frame, i);
			const uint64_t bytes = size(frame, i);
			wrong += memory.MapRegion(at, bytes) ? 0 : 1;
			// The draw reads all of it or a half, so in every other region it joins two buffers.
			wrong += backend.SubmitDispatch(MakeDispatch(1, {at + bytes - 16, 16}, value(frame, i), 4)) ? 0 : 1;
			auto draw        = MakeDraw(2, {at, i % 2 == 0 ? bytes : bytes / 2}, 0, 0.05f);
			draw.image_count = 1;
			draw.images[0]   = {.image_id      = 1'000'000ull + frame * REGIONS + i,
			                    .guest_address = at,
			                    .binding       = 1};
			wrong += backend.SubmitDraw(draw) ? 0 : 1;
		}
		backend.EndFrame();
		++g_progress;
	}
	backend.WaitIdle();
	const auto stats = backend.GetStats();
	const auto mib   = [](uint64_t bytes) { return static_cast<double>(bytes) / static_cast<double>(MIB); };
	fmt::print("  slabs {:.1f} MiB, in use {:.1f} MiB, free in slabs {:.1f} MiB, frame {:.3f} ms\n",
	           mib(stats.vram_slab_bytes), mib(stats.vram_active_bytes), mib(stats.vram_slack_bytes),
	           stats.avg_frame_ms);
	Check(wrong == 0, fmt::format("vram: every command was taken and the results are right ({} not)", wrong));
	CheckHealth(guest, stats, "vram");
}

// ---------------------------------------------------------------------------------------------------------
// indirect: arguments from memory, the image heap, a large upload and labels of the compute queue

struct IndirectRun {
	BackendStats stats;
	uint64_t     untaken   = 0;
	uint64_t     groups    = 0; // Words that a wrong number of groups wrote, or did not write.
	uint64_t     draws     = 0; // Wrong texels.
	uint64_t     labels    = 0; // Results that were not there when their label was.
	uint64_t     beside    = 0; // Wrong texels of the image in the page of the label.
	uint64_t     lost      = 0; // Labels that never came.
	uint64_t     uploads   = 0; // Wrong bytes after the large upload.
	double       label_us  = 0.0;
	uint64_t     label_num = 0;
};

constexpr uint32_t INDIRECT_DISPATCHES = 256; // In a frame, as many with thread counts as with group counts.
constexpr uint32_t INDIRECT_DRAWS      = 64;
constexpr uint32_t INDIRECT_LABELS     = 8;
constexpr uint32_t INDIRECT_UPLOADS    = 20; // Of 1 MiB, in buffers of their own.

std::optional<IndirectRun> RunIndirect(const Options& options, bool pool) {
	constexpr uint64_t ARGS    = 0x6000'0000; // Each frame in flight has its own part of these.
	constexpr uint64_t OUT     = 0x6100'0000;
	constexpr uint64_t IMAGES  = 0x6200'0000;
	constexpr uint64_t COLORS  = 0x6300'0000;
	constexpr uint64_t LABELS  = 0x6400'0000;
	constexpr uint64_t BESIDE  = LABELS + 0x400; // An image in the page of the labels.
	constexpr uint64_t RESULTS = 0x6500'0000;
	constexpr uint64_t UPLOAD  = 0x6800'0000;
	constexpr uint32_t WORDS   = 16; // Groups in x that a dispatch can show.
	constexpr uint32_t LOCAL   = 8;
	constexpr uint32_t PARTS   = 8;  // Of ARGS.
	const auto image = [](uint32_t i) { return IMAGES + i * VkExecutor::IMAGE_BYTES; };
	const auto out   = [](uint32_t i) { return OUT + i * uint64_t {WORDS} * 4; };

	auto config                  = MakeConfig(options);
	config.force_descriptor_pool = pool;
	Guest guest;
	auto& memory = guest.Memory();
	memory.MapRegion(ARGS, 64 * KIB);
	memory.MapRegion(OUT, 64 * KIB);
	memory.MapRegion(IMAGES, 8 * VkExecutor::IMAGE_BYTES);
	memory.MapRegion(COLORS, PAGE);
	memory.MapRegion(LABELS, 64 * KIB);
	memory.MapRegion(RESULTS, PAGE);
	const auto upload = [](uint32_t i) { return UPLOAD + i * 2 * MIB; };
	for (uint32_t i = 0; i < INDIRECT_UPLOADS; ++i) {
		memory.MapRegion(upload(i), MIB);
	}
	if (!guest.Start(config)) {
		return std::nullopt;
	}
	auto&                 backend = guest.Backend();
	IndirectRun           run;
	const auto            taken = [&](bool ok) { run.untaken += ok ? 0 : 1; };
	std::vector<uint32_t> bulk(MIB / 4);
	std::vector<uint32_t> texels(VkExecutor::IMAGE_BYTES / 4);
	const auto            wrong_texels = [&](uint64_t address, uint32_t color) {
		taken(guest.Load(address, texels.data(), VkExecutor::IMAGE_BYTES));
		return static_cast<uint64_t>(std::ranges::count_if(texels, [&](uint32_t texel) { return texel != color; }));
	};
	const auto target = [](DrawDesc draw, uint64_t at) {
		draw.image_count = 1;
		draw.images[0]   = {.image_id = at, .guest_address = at, .writable = true};
		return draw;
	};

	// The images 0..3 hold a colour each, and go to the slots of the heap that the draws sample.
	constexpr std::array<uint32_t, 4> TINTS {0x04030201u, 0x10203040u, 0x08080808u, 0x40302010u};
	taken(guest.Store(COLORS, TINTS.data(), sizeof(TINTS)));
	backend.BeginFrame(0);
	for (uint32_t i = 0; i < TINTS.size(); ++i) {
		taken(backend.SubmitDraw(target(MakeDraw(1, {COLORS, 32}, i, 1.0f), image(i))));
		taken(backend.RegisterImageHeapSlot(100 + i * 7, image(i), image(i)));
	}
	backend.EndFrame();
	const uint32_t tinted = TINTS[0] + TINTS[1] + TINTS[2] + TINTS[3]; // No channel overflows.

	for (uint32_t frame = 1; frame <= WARMUP_FRAME + options.frames; ++frame) {
		const uint64_t args = ARGS + frame % PARTS * 8 * KIB;
		const auto     threads = [&](uint32_t i) { return (i * 5 + frame) % (WORDS * LOCAL + 1); };
		// Stored before the frame, as the game does.
		std::array<uint32_t, INDIRECT_DISPATCHES * 3> counts;
		for (uint32_t i = 0; i < INDIRECT_DISPATCHES; ++i) {
			counts[i * 3]     = i % 2 == 0 ? threads(i) : (threads(i) + LOCAL - 1) / LOCAL;
			counts[i * 3 + 1] = i % 2 == 0 ? 3 : 1; // Three threads are one group too.
			counts[i * 3 + 2] = 1;
		}
		taken(guest.Store(args, counts.data(), sizeof(counts)));
		std::ranges::fill(bulk, frame);
		for (uint32_t i = 0; i < INDIRECT_UPLOADS; ++i) {
			taken(guest.Store(upload(i), bulk.data(), MIB));
		}

		backend.BeginFrame(frame);
		for (uint32_t i = 0; i < INDIRECT_UPLOADS; ++i) {
			taken(backend.SubmitUpload({.range = {upload(i), MIB}}));
		}

		for (uint32_t i = 0; i < INDIRECT_DISPATCHES; ++i) {
			auto fill    = MakeDispatch(1, {out(i), WORDS * 4}, 0, 0, WORDS);
			SetConstants(fill, ComputeConstants {.group_step = 1});
			taken(backend.SubmitDispatch(fill));
		}
		for (uint32_t i = 0; i < INDIRECT_DISPATCHES; ++i) {
			IndirectDispatchDesc desc;
			desc.pass_id               = 2;
			desc.args_addr             = args + i * 12;
			desc.convert_thread_counts = i % 2 == 0;
			desc.local_x               = LOCAL;
			desc.local_y               = 4;
			desc.async_eligible        = i % 4 >= 2;
			desc.buffer_count          = 1;
			desc.buffers[0] = {.guest_address = out(i), .size = WORDS * 4, .binding = 0, .writable = true};
			SetConstants(desc, ComputeConstants {.value = frame, .group_step = 1});
			taken(backend.SubmitDispatchIndirect(desc));
		}

		// The card itself writes the number of vertices, and with it whether there is anything to see.
		const uint64_t draw_args = args + 4 * KIB;
		for (uint32_t i = 0; i < 2; ++i) {
			taken(guest.Store(draw_args + i * 16, std::array<uint32_t, 4> {0, 1, 0, 0}.data(), 16));
			taken(backend.SubmitDispatch(MakeDispatch(3, {draw_args + i * 16, 4}, 3, 0)));
		}
		for (uint32_t i = 0; i < INDIRECT_DRAWS; ++i) {
			const bool heap = i % 2 == 1;
			auto       base = target(MakeDraw(4, {COLORS, 32}, heap ? 7 : i / 2 % 4, 1.0f), image(heap ? 5 : 4));
			if (heap) {
				SetConstants(base, DrawConstants {.color_index = 7, .tex_weight = 1.0f}); // Word 7 is 0.
			}
			IndirectDrawDesc desc;
			desc.pass_id      = base.pass_id;
			desc.args_addr    = draw_args;
			desc.draw_count   = 2;
			desc.buffer_count = base.buffer_count;
			desc.buffers      = base.buffers;
			desc.image_count  = base.image_count;
			desc.images       = base.images;
			std::ranges::copy(base.push_constants, desc.push_constants);
			desc.use_image_heap = heap;
			for (uint32_t slot = 0; slot < HEAP_IMAGE_COUNT; ++slot) {
				desc.heap_image_indices[slot] = 100 + slot * 7;
			}
			taken(backend.SubmitDrawIndirect(desc));
		}
		for (const uint32_t i: {4u, 5u}) {
			backend.ArmLazyLinearImage(image(i), {image(i), VkExecutor::IMAGE_BYTES});
		}

		// Labels in the page of an image that the guest has not read, each after a pass on the compute queue.
		taken(backend.SubmitDraw(target(MakeDraw(5, {COLORS, 32}, frame % 4, 1.0f), BESIDE)));
		backend.ArmLazyLinearImage(BESIDE, {BESIDE, VkExecutor::IMAGE_BYTES});
		for (uint32_t i = 0; i < INDIRECT_LABELS; ++i) {
			auto dispatch = MakeDispatch(6, {RESULTS + i * 64, 4}, frame * 100 + i, 20'000, 8);
			dispatch.async_eligible = true;
			taken(backend.SubmitDispatch(dispatch));
			taken(backend.SubmitAsyncLabel(
			    {.guest_addr = LABELS + i * 8, .value = frame, .width = 8, .after_compute = true}));
		}
		backend.EndFrame();

		const auto start = std::chrono::steady_clock::now();
		for (uint32_t i = 0; i < INDIRECT_LABELS; ++i) {
			uint64_t label = 0;
			// Straight from memory, as a guest that looks at the label again and again.
			while (memory.Read(LABELS + i * 8, &label, sizeof(label)) && label != frame &&
			       std::chrono::steady_clock::now() - start < std::chrono::seconds(5)) {
				std::this_thread::yield();
			}
			run.lost += label == frame ? 0 : 1;
			run.labels += guest.Load32(RESULTS + i * 64) == frame * 100 + i ? 0 : 1;
		}
		if (frame > WARMUP_FRAME) {
			run.label_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
			run.label_num++;
		}
		run.beside += wrong_texels(BESIDE, TINTS[frame % 4]);
		run.draws += wrong_texels(image(4), TINTS[(INDIRECT_DRAWS / 2 - 1) % 4]);
		run.draws += wrong_texels(image(5), tinted);
		std::array<uint32_t, INDIRECT_DISPATCHES * WORDS> words;
		taken(guest.Load(OUT, words.data(), sizeof(words)));
		for (uint32_t i = 0; i < INDIRECT_DISPATCHES; ++i) {
			const uint32_t groups = (threads(i) + LOCAL - 1) / LOCAL;
			for (uint32_t word = 0; word < WORDS; ++word) {
				run.groups += words[i * WORDS + word] == (word < groups ? frame : 0) ? 0 : 1;
			}
		}
		++g_progress;
	}
	// The card's copies: what a dispatch owns comes back from there, also the words that it did not write.
	for (uint32_t i = 0; i < INDIRECT_UPLOADS; ++i) {
		const uint64_t end = upload(i) + MIB;
		taken(backend.SubmitDispatch(MakeDispatch(7, {end - 64, 64}, 1, 0)));
		for (uint64_t at = end - 60; at < end; at += 4) {
			run.uploads += guest.Load32(at) == WARMUP_FRAME + options.frames ? 0 : 1;
		}
	}
	backend.WaitIdle();
	run.stats              = backend.GetStats();
	const std::string name = pool ? "indirect pool" : "indirect push";
	const uint64_t    frames = WARMUP_FRAME + options.frames;
	const auto&       stats  = run.stats;
	Check(run.untaken == 0, fmt::format("{}: every command and access was taken ({} not)", name, run.untaken));
	Check(run.groups == 0 && stats.indirect_dispatches == frames * INDIRECT_DISPATCHES,
	      fmt::format("{}: {} indirect dispatches ran the right groups ({} wrong words)", name,
	                  stats.indirect_dispatches, run.groups));
	Check(run.draws == 0 && stats.indirect_draws == frames * INDIRECT_DRAWS,
	      fmt::format("{}: {} indirect draws, {} with the image heap ({} wrong texels)", name, stats.indirect_draws,
	                  stats.image_heap_draws, run.draws));
	Check(stats.image_heap_draws == frames * INDIRECT_DRAWS / 2, name + ": half of the draws used the image heap");
	Check(run.lost == 0 && run.labels == 0 && stats.async_labels_completed == frames * INDIRECT_LABELS,
	      fmt::format("{}: {} labels, each after its result ({} lost, {} too early)", name,
	                  stats.async_labels_completed, run.lost, run.labels));
	Check(run.beside == 0, fmt::format("{}: the image beside the labels is whole ({} wrong texels)", name, run.beside));
	Check(run.uploads == 0 && stats.upload_ring_bytes >= frames * INDIRECT_UPLOADS * MIB && stats.upload_ring_waits == 0,
	      fmt::format("{}: {} MiB uploaded in a frame, {} waits for room, {} wrong words", name,
	                  stats.upload_ring_bytes / frames / MIB, stats.upload_ring_waits, run.uploads));
	Check((stats.descriptor_pool_binds != 0) == pool, name + ": sets come from where they should");
	CheckHealth(guest, stats, name);
	return run;
}

void Indirect(const Options& options) {
	fmt::print("\nindirect: {} dispatches and {} draws with arguments from memory, {} MiB of uploads and {} labels "
	           "in a frame\n",
	           INDIRECT_DISPATCHES, INDIRECT_DRAWS, INDIRECT_UPLOADS, INDIRECT_LABELS);
	std::vector<std::pair<const char*, IndirectRun>> rows;
	for (const bool pool: options.pool ? std::vector<bool> {true} : std::vector<bool> {false, true}) {
		auto run = RunIndirect(options, pool);
		if (!run) {
			Check(false, "indirect: the backend starts");
			return;
		}
		rows.emplace_back(pool ? "pool" : "push", std::move(*run));
	}
	fmt::print("  {:<12} {:>9} {:>10} {:>14}\n", "descriptors", "stage B", "GPU busy", "labels done us");
	for (const auto& [name, run]: rows) {
		fmt::print("  {:<12} {:>9.3f} {:>10.3f} {:>14.1f}\n", name, run.stats.stage_b_ms, run.stats.gpu_union_busy_ms,
		           run.label_us / static_cast<double>(std::max<uint64_t>(run.label_num, 1)));
	}
}

// ---------------------------------------------------------------------------------------------------------
// trace: the frames of the game itself, as far as the built-in shaders can take their bindings

void Trace(const Options& options) {
	constexpr uint32_t MOST_FRAMES = 16; // Read from the file. More frames play them again.
	constexpr uint64_t ARGS_AT     = 0x7000'0000;
	TraceReplay        replay;
	std::string        err;
	const TraceOptions wanted {.max_frames = std::min(options.frames, MOST_FRAMES), .skip_frames = options.trace_skip};
	if (!LoadTrace(options.trace, wanted, replay, &err)) {
		Check(false, "trace: " + err);
		return;
	}
	Guest guest;
	guest.Memory().MapRegion(replay.arena.address, replay.arena.size);
	guest.Memory().MapRegion(ARGS_AT, PAGE);
	if (!guest.Start(MakeConfig(options))) {
		Check(false, "trace: the backend starts");
		return;
	}
	auto&          backend = guest.Backend();
	const uint32_t count   = static_cast<uint32_t>(replay.frames.size());
	fmt::print("\ntrace: {} frames of {}, {} images, {:.1f} MiB of memory\n", count, options.trace,
	           replay.image_count, static_cast<double>(replay.arena.size) / static_cast<double>(MIB));
	TraceFrameStats game;
	for (const auto& frame: replay.frames) {
		game.draws += frame.stats.draws;
		game.dispatches += frame.stats.dispatches;
		game.indirect += frame.stats.indirect;
		game.async += frame.stats.async;
		game.left_out_buffers += frame.stats.left_out_buffers;
		game.left_out_images += frame.stats.left_out_images;
	}
	fmt::print("  a frame of the game: {} draws, {} dispatches ({} indirect, {} async). Left out: {} buffer and {} "
	           "image bindings\n",
	           game.draws / count, game.dispatches / count, game.indirect / count, game.async / count,
	           game.left_out_buffers / count, game.left_out_images / count);

	guest.Store(ARGS_AT, std::array<uint32_t, 3> {1, 1, 1}.data(), 12);
	std::vector<uint8_t> bytes;
	uint64_t             untaken = 0;
	uint64_t             given   = 0;
	const auto           taken   = [&](bool ok) {
		given++;
		untaken += ok ? 0 : 1;
	};
	BackendStats             before;
	double                   waited = 0.0;
	std::chrono::nanoseconds stores {};
	for (uint32_t frame = 0; frame < WARMUP_FRAME + options.frames; ++frame) {
		if (frame == WARMUP_FRAME) {
			stores = {};
			backend.WaitIdle();
			before = backend.GetStats();
			waited = backend.GpuWaitMs();
		}
		const auto& work = replay.frames[frame % count];
		backend.BeginFrame(frame);
		for (const auto& command: work.commands) {
			switch (command.op) {
				case TraceOp::Upload: {
					const auto& upload = work.uploads[command.index];
					bytes.assign(upload.range.size, static_cast<uint8_t>(frame));
					const auto start = std::chrono::steady_clock::now();
					taken(guest.Store(upload.range.address, bytes.data(), bytes.size()));
					stores += std::chrono::steady_clock::now() - start;
					taken(backend.SubmitUpload(upload));
					break;
				}
				case TraceOp::Draw: {
					auto draw = work.draws[command.index];
					SetConstants(draw, DrawConstants {.extent = 0.04f});
					taken(backend.SubmitDraw(draw));
					break;
				}
				case TraceOp::Dispatch: {
					const auto& dispatch = work.dispatches[command.index];
					auto        desc     = dispatch.desc;
					SetConstants(desc, ComputeConstants {.value = frame});
					if (!dispatch.indirect) {
						taken(backend.SubmitDispatch(desc));
						break;
					}
					IndirectDispatchDesc indirect;
					indirect.pass_id               = desc.pass_id;
					indirect.shader_hash           = desc.shader_hash;
					indirect.args_addr             = ARGS_AT;
					indirect.convert_thread_counts = true;
					indirect.async_eligible        = desc.async_eligible;
					indirect.buffer_count          = desc.buffer_count;
					indirect.image_count           = desc.image_count;
					indirect.buffers               = desc.buffers;
					indirect.images                = desc.images;
					std::ranges::copy(desc.push_constants, indirect.push_constants);
					taken(backend.SubmitDispatchIndirect(indirect));
					break;
				}
			}
		}
		backend.EndFrame();
		++g_progress;
	}
	backend.WaitIdle();
	const auto   last  = backend.GetStats();
	const auto   stats = Since(before, last);
	const double wait  = (backend.GpuWaitMs() - waited) / options.frames;
	const auto   each  = [&](uint64_t now, uint64_t then) { return (now - then) / options.frames; };
	fmt::print("  replayed in a frame: {} draws, {} dispatches ({} indirect, {} async), {} KiB of uploads\n",
	           stats.draws / options.frames, stats.dispatches / options.frames,
	           each(last.indirect_dispatches, before.indirect_dispatches), stats.async_dispatches / options.frames,
	           each(last.upload_ring_bytes, before.upload_ring_bytes) / KIB);
	// Ranges are shrunk to fit the arena, so many more stores than in the game hit a page with results of the card.
	const double guest_ms = std::chrono::duration<double, std::milli>(stores).count() / options.frames;
	fmt::print("  stage A {:.3f} ms without the stores of the guest, which take {:.3f} ms with their faults and {} "
	           "copies back\n",
	           stats.stage_a_ms - guest_ms, guest_ms, each(last.readback_demand_count, before.readback_demand_count));
	fmt::print("  stage B {:.3f} ms ({:.3f} of it waits for the card), GPU busy {:.3f} ms, frame {:.3f} ms\n",
	           stats.stage_b_ms, wait, stats.gpu_union_busy_ms, stats.avg_frame_ms);
	PrintStages({{{.name = "trace"}, {.stats = stats}}});
	Check(untaken == 0, fmt::format("trace: every command was taken ({} of {} not)", untaken, given));
	Check(backend.FailedOps() == 0, fmt::format("trace: no failed command ({})", backend.FailedOps()));
	Check(last.push_verify_mismatches == 0, "trace: no mismatch of push descriptors");
	if (backend.ValidationActive()) {
		Check(backend.ValidationErrors() == 0, fmt::format("trace: no validation error ({})", backend.ValidationErrors()));
	}
}

// ---------------------------------------------------------------------------------------------------------
// vmem: the page faults of a frame of the game, by a log of it, as real ones of this process

struct VmemRun {
	BackendStats          stats;
	VmemStats             vmem; // Of the measured frames.
	FaultWorkload::Result work; // Likewise, but the errors are of all frames.
	double                frame_ms  = 0.0;
	double                median_ms = 0.0;
	double                wait_ms   = 0.0; // Of Stage B for the card, in a frame.
	uint64_t              ring_hits = 0;
	uint64_t              demands   = 0;
};

std::optional<VmemRun> RunVmem(const Options& options, const LogFaultProfile& log, bool on) {
	auto config                = MakeConfig(options);
	config.vmem_late_closes    = on;
	config.vmem_load_in_place  = on;
	config.vmem_store_in_place = on;
	config.vmem_fast_writes    = on;
	config.scalar_publish_ring = on;
	OsGuestMemory      memory(config);
	GpuV2Backend       backend; // Goes before the memory.
	BackendFaultClient client(backend);
	FaultWorkload      work(log, memory, backend);
	std::string        err;
	if (!backend.Initialize(config, memory, &err) || !memory.Initialize(client, &err)) {
		fmt::print("  cannot start: {}\n", err);
		return std::nullopt;
	}
	if (!work.Map()) {
		fmt::print("  no memory for the guest\n");
		return std::nullopt;
	}
	VmemStats             before;
	BackendStats          backend_before;
	double                waited = 0.0;
	FaultWorkload::Result work_before;
	std::vector<double>   times;
	for (uint32_t frame = 0; frame < WARMUP_FRAME + options.frames; ++frame) {
		if (frame == WARMUP_FRAME) {
			backend.WaitIdle();
			before         = memory.GetStats();
			backend_before = backend.GetStats();
			waited         = backend.GpuWaitMs();
			work_before    = work.GetResult();
		}
		const auto start = std::chrono::steady_clock::now();
		work.Frame(frame);
		if (frame >= WARMUP_FRAME) {
			times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
		}
		++g_progress;
	}
	backend.WaitIdle();
	VmemRun run;
	run.stats     = backend.GetStats();
	run.wait_ms   = (backend.GpuWaitMs() - waited) / options.frames;
	run.vmem      = memory.GetStats();
	run.ring_hits = run.stats.readback_scalar_ring_hits - backend_before.readback_scalar_ring_hits;
	run.demands   = run.stats.readback_demand_count - backend_before.readback_demand_count;
	for (const auto field: {&VmemStats::hw_read_faults, &VmemStats::hw_write_faults, &VmemStats::loads_in_place,
	                        &VmemStats::stores_in_place, &VmemStats::fast_writes_ops, &VmemStats::fast_writes_bytes,
	                        &VmemStats::fast_writes_gpu, &VmemStats::fast_writes_hot_opens,
	                        &VmemStats::fast_writes_fallbacks, &VmemStats::virtual_protect_calls,
	                        &VmemStats::pages_protected, &VmemStats::late_close_asked, &VmemStats::late_close_made,
	                        &VmemStats::late_close_waits}) {
		run.vmem.*field -= before.*field;
	}
	run.vmem.protect_total_us -= before.protect_total_us;
	run.vmem.fault_total_us -= before.fault_total_us;
	run.stats = Since(backend_before, run.stats);
	run.work  = work.GetResult();
	for (const auto field: {&FaultWorkload::Result::stores, &FaultWorkload::Result::loads,
	                        &FaultWorkload::Result::fast_calls, &FaultWorkload::Result::fast_bytes}) {
		run.work.*field -= work_before.*field;
	}
	for (const double time: times) {
		run.frame_ms += time / static_cast<double>(times.size());
	}
	std::ranges::sort(times);
	run.median_ms = times[times.size() / 2];

	work.Verify();
	const auto&       result = work.GetResult();
	const std::string name   = on ? "vmem full V2" : "vmem baseline";
	Check(result.untaken == 0, fmt::format("{}: every command was taken ({} not)", name, result.untaken));
	Check(result.corrupt == 0, fmt::format("{}: 0 wrong bytes in guest memory ({})", name, result.corrupt));
	Check(result.stale == 0, fmt::format("{}: 0 stale reads of counters, labels and draws ({})", name, result.stale));
	Check(result.leaks == 0, fmt::format("{}: 0 mixed-page leaks ({})", name, result.leaks));
	Check(backend.FailedOps() == 0, fmt::format("{}: no failed command ({})", name, backend.FailedOps()));
	if (backend.ValidationActive()) {
		Check(backend.ValidationErrors() == 0,
		      fmt::format("{}: no validation error ({})", name, backend.ValidationErrors()));
	}
	return run;
}

void Vmem(const Options& options) {
	auto log = LogFaultProfile::Default();
	if (!options.vmem_log.empty()) {
		std::string err;
		if (!LogFaultProfile::ParseFile(options.vmem_log, log, &err)) {
			Check(false, fmt::format("vmem: the log can be used ({})", err));
			return;
		}
	}
	fmt::print("\nvmem: the page faults of a frame of {}, {} blocks from play, {:.1f} fps there\n", log.source, log.blocks,
	           log.fps);
	const auto off = RunVmem(options, log, false);
	const auto on  = RunVmem(options, log, true);
	if (!off || !on) {
		Check(false, "vmem: it starts");
		return;
	}
	const double n    = options.frames;
	const auto   line = [&](const char* name, std::optional<double> logged, double baseline, double full) {
		fmt::print("  {:<42} {:>10} {:>12.1f} {:>12.1f}\n", name, logged ? fmt::format("{:.1f}", *logged) : "-", baseline,
		           full);
	};
	const auto each = [&](const char* name, std::optional<double> logged, uint64_t VmemStats::*field) {
		line(name, logged, static_cast<double>(off->vmem.*field) / n, static_cast<double>(on->vmem.*field) / n);
	};
	const auto percent = [](double part, double all) { return all > 0.0 ? part * 100.0 / all : 0.0; };
	fmt::print("  {:<42} {:>10} {:>12} {:>12}\n", "in a frame", "log", "baseline", "full V2");
	line("frame ms, average", std::nullopt, off->frame_ms, on->frame_ms);
	line("frame ms, median", std::nullopt, off->median_ms, on->median_ms);
	line("stage B ms", std::nullopt, off->stats.stage_b_ms, on->stats.stage_b_ms);
	line("  of it waits for the card", std::nullopt, off->wait_ms, on->wait_ms);
	line("card busy ms", std::nullopt, off->stats.gpu_union_busy_ms, on->stats.gpu_union_busy_ms);
	line("stores of the guest to mixed pages", log.write_faults, static_cast<double>(off->work.stores) / n,
	     static_cast<double>(on->work.stores) / n);
	line("loads from mixed pages and of counters", log.read_faults, static_cast<double>(off->work.loads) / n,
	     static_cast<double>(on->work.loads) / n);
	each("write faults", log.write_faults, &VmemStats::hw_write_faults);
	each("read faults", log.read_faults, &VmemStats::hw_read_faults);
	line("write faults in place, %", percent(log.stores_in_place, log.write_faults),
	     percent(static_cast<double>(off->vmem.stores_in_place), static_cast<double>(off->vmem.hw_write_faults)),
	     percent(static_cast<double>(on->vmem.stores_in_place), static_cast<double>(on->vmem.hw_write_faults)));
	line("read faults in place, %", percent(log.loads_in_place, log.read_faults),
	     percent(static_cast<double>(off->vmem.loads_in_place), static_cast<double>(off->vmem.hw_read_faults)),
	     percent(static_cast<double>(on->vmem.loads_in_place), static_cast<double>(on->vmem.hw_read_faults)));
	line("ms in faults, with waits for the card", std::nullopt, off->vmem.fault_total_us / 1e3 / n,
	     on->vmem.fault_total_us / 1e3 / n);
	line("us of a fault", std::nullopt,
	     off->vmem.fault_total_us / std::max(1.0, static_cast<double>(off->vmem.hw_write_faults + off->vmem.hw_read_faults)),
	     on->vmem.fault_total_us / std::max(1.0, static_cast<double>(on->vmem.hw_write_faults + on->vmem.hw_read_faults)));
	line("copies and fills of the libraries", log.libc_calls + log.agc_calls, static_cast<double>(off->work.fast_calls) / n,
	     static_cast<double>(on->work.fast_calls) / n);
	line("KiB of these", log.libc_kb + log.agc_kb, static_cast<double>(off->work.fast_bytes) / 1024.0 / n,
	     static_cast<double>(on->work.fast_bytes) / 1024.0 / n);
	each("of them past closed pages, without a fault", log.libc_calls + log.agc_calls, &VmemStats::fast_writes_ops);
	each("parts beside bytes of the card", log.gpu_parts, &VmemStats::fast_writes_gpu);
	each("hot pages opened", log.opened_pages, &VmemStats::fast_writes_hot_opens);
	each("VirtualProtect calls", std::nullopt, &VmemStats::virtual_protect_calls);
	each("pages in these", std::nullopt, &VmemStats::pages_protected);
	line("ms in VirtualProtect, all threads", std::nullopt, off->vmem.protect_total_us / 1e3 / n,
	     on->vmem.protect_total_us / 1e3 / n);
	each("late closes asked for", log.late_asked, &VmemStats::late_close_asked);
	each("late closes, calls", log.late_made, &VmemStats::late_close_made);
	each("waits for a late close", std::nullopt, &VmemStats::late_close_waits);
	line("readbacks on demand", log.readback_loads + log.readback_stores, static_cast<double>(off->demands) / n,
	     static_cast<double>(on->demands) / n);
	line("counters from the scalar ring", std::nullopt, static_cast<double>(off->ring_hits) / n,
	     static_cast<double>(on->ring_hits) / n);

	const auto& plain = off->vmem;
	const auto& full  = on->vmem;
	Check(plain.loads_in_place + plain.stores_in_place + plain.fast_writes_ops + plain.late_close_asked + off->ring_hits == 0,
	      "vmem baseline: everything is off");
	Check(full.stores_in_place != 0 && full.loads_in_place != 0 && full.fast_writes_ops != 0 && full.late_close_made != 0 &&
	          on->ring_hits != 0,
	      "vmem full V2: everything is in use");
	Check(full.fast_writes_fallbacks == 0,
	      fmt::format("vmem full V2: no fast write had to fall back ({})", full.fast_writes_fallbacks));
}

// ---------------------------------------------------------------------------------------------------------

constexpr std::string_view USAGE = R"(kyty_gpu_v2_demo [options]
  --frames N                      frames to measure (30)
  --workload all|heavy|async|coherence|vram|indirect|vmem
  --vmem-log FILE                 for vmem, a log of the game with [PERF_DIAG] blocks (built-in numbers)
  --trace FILE                    replay the frames of a chunk.trace instead
  --trace-skip N                  leave out its first frames, which are often from loading (1)
  --push off|incremental|verify   only this mode, instead of comparing all
  --pool                          descriptor pools instead of push descriptors
  --async on|off                  likewise
  --scalar-ring on|off            likewise
  --block-mb N                    slab size, 4 to 64 (16)
  --validation                    with the Vulkan validation layer
)";

bool ParseNumber(std::string_view text, uint32_t low, uint32_t high, uint32_t& out) {
	const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), out);
	return error == std::errc {} && end == text.data() + text.size() && out >= low && out <= high;
}

bool ParseSwitch(std::string_view text, std::optional<bool>& out) {
	if (text != "on" && text != "off") {
		return false;
	}
	out = text == "on";
	return true;
}

bool Parse(int argc, char** argv, Options& options) {
	for (int i = 1; i < argc; ++i) {
		const std::string_view name = argv[i];
		if (name == "--validation") {
			options.validation = true;
			continue;
		}
		if (name == "--pool") {
			options.pool = true;
			continue;
		}
		if (i + 1 >= argc) {
			return false;
		}
		const std::string_view value = argv[++i];
		if (name == "--frames") {
			if (!ParseNumber(value, 1, 100'000, options.frames)) {
				return false;
			}
		} else if (name == "--block-mb") {
			if (!ParseNumber(value, 4, 64, options.block_mb)) {
				return false;
			}
		} else if (name == "--workload") {
			options.workload = value;
			if (value != "all" && value != "heavy" && value != "async" && value != "coherence" && value != "vram" &&
			    value != "indirect" && value != "vmem") {
				return false;
			}
		} else if (name == "--vmem-log") {
			options.vmem_log = value;
		} else if (name == "--trace") {
			options.trace = value;
		} else if (name == "--trace-skip") {
			if (!ParseNumber(value, 0, 100'000, options.trace_skip)) {
				return false;
			}
		} else if (name == "--push") {
			if (value == "off") {
				options.push = PushDescriptorMode::Off;
			} else if (value == "incremental") {
				options.push = PushDescriptorMode::Incremental;
			} else if (value == "verify") {
				options.push = PushDescriptorMode::Verify;
			} else {
				return false;
			}
		} else if (name == "--async") {
			if (!ParseSwitch(value, options.async)) {
				return false;
			}
		} else if (name == "--scalar-ring") {
			if (!ParseSwitch(value, options.ring)) {
				return false;
			}
		} else {
			return false;
		}
	}
	return true;
}

} // namespace

int main(int argc, char** argv) {
	Options options;
	if (!Parse(argc, argv, options)) {
		fmt::print("{}", USAGE);
		return 64;
	}
	{
		Guest guest;
		if (!guest.Start(MakeConfig(options))) {
			return 3;
		}
		fmt::print("{}, {} compute queue, {} frames, {} MiB slabs{}\n", guest.Backend().DeviceName(),
		           guest.Backend().HasAsyncCompute() ? "with a" : "without a", options.frames, options.block_mb,
		           guest.Backend().ValidationActive() ? ", validation on" : "");
		if (options.validation && !guest.Backend().ValidationActive()) {
			Check(false, "the validation layer is there");
		}
	}
	const Watchdog watchdog;
	const auto     wanted = [&](std::string_view name) {
		return options.trace.empty() && (options.workload == "all" || options.workload == name);
	};
	if (!options.trace.empty()) {
		Trace(options);
	}
	if (wanted("heavy")) {
		Heavy(options);
	}
	if (wanted("async")) {
		Async(options);
	}
	if (wanted("coherence")) {
		Coherence(options);
	}
	if (wanted("vram")) {
		Vram(options);
	}
	if (wanted("indirect")) {
		Indirect(options);
	}
	if (wanted("vmem")) {
		Vmem(options);
	}
	fmt::print("\n{}\n", g_failed == 0 ? "All checks passed." : fmt::format("{} checks failed.", g_failed));
	return g_failed == 0 ? 0 : 1;
}
