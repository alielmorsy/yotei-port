// Runs the V2 renderer on made-up work of the size of a frame of Ghost of Yotei, on a real card and without
// the game, and checks what comes out. Ends with 0 only if every check passed.

#include "graphics/gpu_v2/exec/gpuV2Backend.h"
#include "graphics/gpu_v2/public/guestMemory.h"

#include <algorithm>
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

const char* Name(PushDescriptorMode mode) {
	switch (mode) {
		case PushDescriptorMode::Off: return "off";
		case PushDescriptorMode::Incremental: return "incremental";
		case PushDescriptorMode::Verify: return "verify";
	}
	return "?";
}

// ---------------------------------------------------------------------------------------------------------
// heavy: the number of commands of a real frame, to measure what one costs on the CPU

constexpr uint32_t HEAVY_BATCHES    = 5;
constexpr uint32_t HEAVY_DRAWS      = 500; // In a batch: 2,500 in a frame.
constexpr uint32_t HEAVY_DISPATCHES = 700; // 3,500 in a frame.
constexpr uint32_t HEAVY_OPS        = HEAVY_BATCHES * (HEAVY_DRAWS + HEAVY_DISPATCHES);
constexpr uint32_t HEAVY_IMAGES     = 64;

struct HeavyRun {
	BackendStats stats;
	bool         right = false;
};

std::optional<HeavyRun> RunHeavy(const Options& options, PushDescriptorMode mode) {
	constexpr uint64_t SLICE    = 256; // Constants of one command.
	constexpr uint64_t DATA     = (HEAVY_OPS * SLICE + 64 * KIB - 1) / (64 * KIB) * (64 * KIB);
	constexpr uint32_t COPIES   = 4;   // Of the constants, as the card still reads those of earlier frames.
	constexpr uint64_t DATA_AT  = 0x1000'0000;
	constexpr uint64_t OUT_AT   = 0x2000'0000;
	constexpr uint32_t OUTPUTS  = HEAVY_BATCHES * HEAVY_DISPATCHES;
	constexpr uint64_t OUT_STEP = 16;

	auto config                 = MakeConfig(options);
	config.push_descriptor_mode = mode;
	Guest guest;
	guest.Memory().MapRegion(DATA_AT, DATA * COPIES);
	guest.Memory().MapRegion(OUT_AT, OUTPUTS * OUT_STEP);
	if (!guest.Start(config)) {
		return std::nullopt;
	}
	auto&                 backend = guest.Backend();
	std::vector<uint32_t> data(DATA / 4);
	BackendStats          before;
	const uint32_t        frames = WARMUP_FRAME + options.frames;
	const auto            value  = [](uint32_t frame, uint32_t index) { return frame * 100'000u + index; };
	bool                  taken  = true;

	for (uint32_t frame = 0; frame < frames; ++frame) {
		if (frame == WARMUP_FRAME) {
			backend.WaitIdle(); // So that the card's times are of the same frames.
			before = backend.GetStats();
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
	for (uint32_t output = 0; output < OUTPUTS; output += 97) {
		run.right &= guest.Load32(OUT_AT + output * OUT_STEP) == value(frames - 1, output);
	}
	Check(run.right, fmt::format("heavy {}: every command was taken and the results are right", Name(mode)));
	CheckHealth(guest, run.stats, fmt::format("heavy {}", Name(mode)));
	return run;
}

void Heavy(const Options& options) {
	fmt::print("\nheavy: {} draws and {} dispatches in a frame, 48% with the images of the one before\n",
	           HEAVY_BATCHES * HEAVY_DRAWS, HEAVY_BATCHES * HEAVY_DISPATCHES);
	std::vector<PushDescriptorMode> modes {PushDescriptorMode::Off, PushDescriptorMode::Incremental,
	                                       PushDescriptorMode::Verify};
	if (options.push) {
		modes = {*options.push};
	}
	std::vector<std::pair<PushDescriptorMode, BackendStats>> rows;
	for (const auto mode: modes) {
		const auto run = RunHeavy(options, mode);
		if (!run) {
			Check(false, "heavy: the backend starts");
			return;
		}
		rows.emplace_back(mode, run->stats);
	}
	fmt::print("  {:<12} {:>9} {:>9} {:>12} {:>11} {:>10} {:>14} {:>10}\n", "push", "stage A", "stage B",
	           "handover us", "GPU busy", "frame ms", "skipped/frame", "mismatches");
	for (const auto& [mode, stats]: rows) {
		fmt::print("  {:<12} {:>9.3f} {:>9.3f} {:>12.1f} {:>11.3f} {:>10.3f} {:>14} {:>10}\n", Name(mode),
		           stats.stage_a_ms, stats.stage_b_ms, stats.handover_avg_us, stats.gpu_union_busy_ms,
		           stats.avg_frame_ms, stats.push_skipped_bindings / std::max<uint64_t>(stats.frames, 1),
		           stats.push_verify_mismatches);
	}
	for (const auto& [mode, stats]: rows) {
		if (mode == PushDescriptorMode::Off) {
			Check(stats.push_skipped_bindings == 0, "heavy off: nothing was left out");
		} else {
			Check(stats.push_skipped_bindings != 0,
			      fmt::format("heavy {}: bindings were left out", Name(mode)));
		}
		if (mode == PushDescriptorMode::Verify) {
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

constexpr std::string_view USAGE = R"(kyty_gpu_v2_demo [options]
  --frames N                      frames to measure (30)
  --workload all|heavy|async|coherence|vram
  --push off|incremental|verify   only this mode, instead of comparing all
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
			if (value != "all" && value != "heavy" && value != "async" && value != "coherence" && value != "vram") {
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
	const auto     wanted = [&](std::string_view name) { return options.workload == "all" || options.workload == name; };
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
	fmt::print("\n{}\n", g_failed == 0 ? "All checks passed." : fmt::format("{} checks failed.", g_failed));
	return g_failed == 0 ? 0 : 1;
}
