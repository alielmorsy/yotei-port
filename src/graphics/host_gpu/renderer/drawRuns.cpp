#include "graphics/host_gpu/renderer/drawRuns.h"

#include "common/assert.h"
#include "common/config.h"
#include "common/emulatorConfig.h"
#include "common/longFrames.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/renderer/commandTimes.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderDraw.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <type_traits>
#include <variant>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::Graphics {

namespace {

// Neighbours mostly share their pixel stage, which a thread then prepares once.
// KYTY_DRAW_BATCH=<n> (1..8), default 2 to reduce head-of-line delay when the GPU thread catches up.
constexpr long DefaultBatch = 2;
// KYTY_DRAW_WORTH_WAKING=<n> (1..16), default 4 to wake workers on shorter runs.
constexpr long DefaultWorthWaking = 4;
// KYTY_DRAW_PRIORITY=<0|1|2>: 0=Normal, 1=AboveNormal (default), 2=Highest.
constexpr long DefaultPriority = 1;
// A thread that sleeps between two runs is late for the next one: the GPU thread has done the short ones
// by itself before it wakes. So the threads stay awake while the GPU thread is at a frame.
// KYTY_DRAW_SPIN=<us>, 0 for the 30 us of before.
constexpr long     DefaultSpin = 100;
constexpr auto     ShortWait   = std::chrono::microseconds(30);

uint64_t ReadBatchSize() {
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	return Config::GetGpuBackendConfig().draw_batch;
#else
	const char* env = std::getenv("KYTY_DRAW_BATCH");
	return static_cast<uint64_t>(env != nullptr ? std::clamp(std::atol(env), 1l, 8l) : DefaultBatch);
#endif
}

uint64_t ReadWorthWaking() {
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	return Config::GetGpuBackendConfig().draw_worth_waking;
#else
	const char* env = std::getenv("KYTY_DRAW_WORTH_WAKING");
	return static_cast<uint64_t>(env != nullptr ? std::clamp(std::atol(env), 1l, 16l)
	                                            : DefaultWorthWaking);
#endif
}

int ReadDrawPriority() {
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
	return static_cast<int>(Config::GetGpuBackendConfig().draw_priority);
#else
	const char* env = std::getenv("KYTY_DRAW_PRIORITY");
	return static_cast<int>(env != nullptr ? std::clamp(std::atol(env), 0l, 2l) : DefaultPriority);
#endif
}

void ApplyWorkerPriority(int priority) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (priority >= 2) {
		(void)Common::Thread::SetCurrentPriorityHighest();
	} else if (priority == 1) {
		Common::Thread::SetCurrentPriorityAboveNormal();
	} else {
		Common::Thread::SetCurrentPriorityNormal();
	}
#else
	(void)priority;
#endif
}

std::chrono::microseconds SpinTime() {
	const char* env  = std::getenv("KYTY_DRAW_SPIN");
	const auto  time = env != nullptr ? std::clamp(std::atol(env), 0l, 100000l) : DefaultSpin;
	return time != 0 ? std::chrono::microseconds(time) : ShortWait;
}

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#else
	std::this_thread::yield();
#endif
}

} // namespace

DrawRuns::DrawRuns(RenderContext& context, uint32_t threads)
    : m_context(context), m_slots(std::make_unique<Slot[]>(MaxDraws)), m_spin_time(SpinTime()),
      m_batch_size(ReadBatchSize()), m_worth_waking(ReadWorthWaking()),
      m_priority(ReadDrawPriority()) {
	if (const char* env = std::getenv("KYTY_DRAW_RANGES"); env != nullptr) {
		m_describes = std::strcmp(env, "0") != 0;
	}
	if (g_parallel_draws != 0) [[unlikely]] {
		m_stream = std::make_unique<DrawStream>(context.GetGraphics(), context.GetCommandScheduler(), g_parallel_draws == 2);
	}
	if (g_early_look != 0) [[unlikely]] {
		m_early_look = std::make_unique<EarlyLook>(*context.GetPipelineCache().GetReadAhead(), &context);
	}
	m_finders.reserve(threads);
	m_writers.reserve(threads);
	m_threads.reserve(threads);
	for (uint32_t i = 0; i < threads; ++i) {
		m_finders.push_back(context.GetPipelineCache().NewFinder());
		m_writers.push_back(m_stream != nullptr ? std::make_unique<DrawStream::Writer>(*m_stream) : nullptr);
	}
	for (uint32_t i = 0; i < threads; ++i) {
		m_threads.emplace_back([this, &own = *m_finders[i], writer = m_writers[i].get()](const std::stop_token& stop) {
			Work(stop, own, writer);
		});
	}
}

DrawRuns::~DrawRuns() {
	for (auto& thread: m_threads) {
		thread.request_stop();
	}
	EarlyNotes::g_wake.fetch_add(1);
	EarlyNotes::g_wake.notify_all();
	m_threads.clear();
}

void DrawRuns::Add(const NotedArgs& args, const TableReadAhead::Place& place, uint32_t opcode,
                   const DrawRegisters& registers, bool context_changed) {
	EXIT_IF(Full());
	auto& slot = At(m_added);
	auto& draw = slot.draw;
	const bool dispatch = std::holds_alternative<DispatchArgs>(args);
	slot.progress.store(Progress::Waiting, std::memory_order_relaxed);
	if (Empty()) {
		EXIT_IF(m_stores_done != m_stores.size());
		m_stores.clear();
		m_stores_done = 0;
		m_first       = m_added;
		m_dispatches  = dispatch;
		m_past_wait   = false;
	}
	EXIT_IF(m_dispatches != dispatch); // A draw may take its context from the one before it.
	draw.ready       = false;
	draw.tables.pixel.module = nullptr;
	draw.args        = args;
	const auto records = std::visit(
	    [](const auto& value) {
		    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(value)>, DispatchArgs>) {
			    return DrawIndirectArgs {};
		    } else {
			    return value.indirect;
		    }
	    },
	    args);
	draw.state.indirect_offsets = records.offsets;
	draw.state.indirect_draw    = records.address != 0;
	draw.place       = place;
	draw.opcode      = opcode;
	draw.window      = Window();
	if (m_stream != nullptr) [[unlikely]] draw.copies = draw.window | m_drops << 40u;
	draw.stores      = m_stores_noted;
	draw.tables.checked = m_past_wait && g_runs_past_waits == 2;
	m_point_is_last  = m_point_is_last && m_flushes.count == 0;
	draw.flushes     = TakeFlushes();
	if (dispatch) {
		draw.shaders.SetCs(registers.shaders.GetCs());
		draw.context = nullptr;
	} else {
		draw.user_config = registers.user_config;
		draw.shaders     = registers.shaders;
		if (context_changed || Empty()) {
			// The slots take turns by the number of the context, not of the draw. The draws that wait have fewer
			// contexts than there are slots, so this one's is free, also if one from long ago is still in use.
			draw.context_number = ++m_contexts;
			auto& own           = At(m_contexts).draw.own_context;
			own                 = registers.context;
			draw.context        = &own;
		} else {
			const auto& previous = At(m_added - 1u).draw;
			draw.context         = previous.context;
			draw.context_number  = previous.context_number;
		}
	}
	m_added++;
	// Sequentially consistent, as are the sleeper's accesses: either it sees the draw or this sees it.
	m_published.store(m_added);
	if (!m_waking && EarlyNotes::g_sleeping.load() != 0 && m_added - m_claimed.load(std::memory_order_relaxed) >= m_worth_waking)
	    [[unlikely]] {
		m_waking = true;
		EarlyNotes::g_wake.fetch_add(1);
		EarlyNotes::g_wake.notify_all();
	}
}

void DrawRuns::NoteFlush(bool compute) {
	EXIT_IF(Empty());
	m_flushes.count++;
	m_flushes.compute |= compute;
	m_open_flushes++;
	PerfDiag::GetStats().run_flushes.fetch_add(1, std::memory_order_relaxed);
}

uint64_t DrawRuns::Window() const {
	return m_context.GetBufferCache().DrawWindow() + m_open_flushes + (m_stores.size() - m_stores_done) - m_open_lists;
}

static bool Touch(const GuestRange& a, const GuestRange& b) noexcept {
	return a.size != 0 && b.size != 0 && a.address < b.End() && b.address < a.End();
}

bool DrawRuns::NoteStore(const uint32_t* packet, const GuestRange& range, bool point) {
	EXIT_IF(Empty());
	const size_t most = g_runs_past_waits != 0 ? MaxStores : MaxStoresBeforeWaits;
	if (m_stores.size() >= most) [[unlikely]] {
		// Those that no waiting draw can have missed.
		const auto old = std::find_if(m_stores.begin(), m_stores.begin() + static_cast<std::ptrdiff_t>(m_stores_done),
		                              [this](const auto& store) { return store.until > m_recorded; });
		m_stores_done -= static_cast<size_t>(old - m_stores.begin());
		m_stores.erase(m_stores.begin(), old);
		if (m_stores.size() >= most) {
			return false;
		}
	}
	m_stores.push_back({.packet = packet, .range = range, .flushes = TakeFlushes(), .before = m_added, .point = point});
	m_stores_noted++;
	m_open_points += point ? 1u : 0u;
	m_open_lists += point && packet == nullptr ? 1u : 0u;
	m_point_is_last = point;
	m_past_wait |= point;
	if (!point) {
		PerfDiag::GetStats().run_stores.fetch_add(1, std::memory_order_relaxed);
	}
	return true;
}

EarlyList& DrawRuns::AddEarlyList() {
	EXIT_IF(Empty() || !m_dispatches);
	if (!HasEarlyLists()) {
		m_early.clear();
		m_early_checked = 0;
	}
	auto& list   = m_early.emplace_back();
	list.flushes = m_flushes;
	list.before  = m_added;
	list.stores  = m_stores_noted;
	PerfDiag::GetStats().run_early_lists.fetch_add(1, std::memory_order_relaxed);
	return list;
}

void DrawRuns::DropFromEarlyList() {
	const auto* list = NextEarlyList();
	EXIT_IF(list == nullptr || list->before != m_recorded || list->stores != m_stores_made.load(std::memory_order_relaxed));
	const auto flushes = list->flushes;
	Drop(flushes);
	PerfDiag::GetStats().run_drops.fetch_add(1, std::memory_order_relaxed);
}

void DrawRuns::DropFromPoint() {
	const auto* store = NextStore();
	EXIT_IF(store == nullptr || !store->point || store->before != m_recorded);
	auto& stats = PerfDiag::GetStats();
	stats.run_goes_back.fetch_add(1, std::memory_order_relaxed);
	stats.run_dropped.fetch_add(m_added - m_recorded, std::memory_order_relaxed);
	Drop({});
}

void DrawRuns::Drop(const NotedFlushes& flushes) {
	// No thread may begin another one, and those at work have to finish before the slots are used again.
	auto claimed = m_claimed.load(std::memory_order_relaxed);
	while (claimed < m_added &&
	       !m_claimed.compare_exchange_weak(claimed, m_added, std::memory_order_acquire)) {
	}
	for (auto dropped = m_recorded; dropped < std::min(claimed, m_added); ++dropped) {
		while (At(dropped).progress.load(std::memory_order_acquire) == Progress::Waiting) Pause();
		if (m_stream != nullptr) [[unlikely]] ReleaseStream(At(dropped).draw);
	}
	m_recorded = m_added;
	m_waking   = false;
	m_drops++;
	m_stores.resize(m_stores_done);
	m_stores_noted  = m_stores_made.load(std::memory_order_relaxed);
	m_flushes       = flushes;
	m_open_flushes  = m_flushes.count;
	m_open_points   = 0;
	m_open_lists    = 0;
	m_point_is_last = false;
	m_early.clear();
	m_early_checked = 0;
}

bool DrawRuns::StoresTo(const GuestRange& range) const noexcept {
	return LastStoreTo(range) != nullptr;
}

const NotedStore* DrawRuns::LastStoreTo(const GuestRange& range) const noexcept {
	for (auto i = m_stores.size(); i != m_stores_done; --i) {
		if (Touch(m_stores[i - 1u].range, range)) {
			return &m_stores[i - 1u];
		}
	}
	return nullptr;
}

bool DrawRuns::HasOldVertexTables(const NotedDraw& draw) const noexcept {
	return !m_dispatches && draw.ready &&
	       std::any_of(m_stores.begin(), m_stores.begin() + static_cast<std::ptrdiff_t>(m_stores_done),
	                   [&](const auto& store) { return store.until > m_recorded && ReadsVertexTables(draw, store.range); });
}

bool DrawRuns::ReadsVertexTables(const NotedDraw& draw, const GuestRange& range) noexcept {
	const auto& info = draw.state.vertex_info[0];
	if (!info.has_dynamic_vertex_fetch) {
		return false;
	}
	// As ShaderApplyAttribSemantics reads them, up to the last entry that its indices can name.
	const auto& words   = draw.shaders.GetVs().gs_user_sgpr.value;
	const auto  address = [&](int reg) { return words[reg] | uint64_t {words[reg + 1]} << 32u; };
	const GuestRange attributes {address(info.fetch_attrib_reg), 256u * sizeof(uint32_t)};
	const GuestRange buffers {address(info.fetch_buffer_reg), 32u * sizeof(ShaderBufferResource)};
	return Touch(range, attributes) || Touch(range, buffers);
}

NotedDraw& DrawRuns::Next() {
	EXIT_IF(Empty());
	auto& slot  = At(m_recorded);
	auto  first = m_recorded;
	m_at.store(first, std::memory_order_relaxed);
	if (m_claimed.load(std::memory_order_relaxed) == first &&
	    m_claimed.compare_exchange_strong(first, first + 1u, std::memory_order_acquire)) {
		PerfDiag::RecordRunMiss(m_dispatches, IsShort() ? PerfDiag::RunMiss::OwnShort : PerfDiag::RunMiss::Own);
		slot.draw.miss = PerfDiag::t_run_miss;
		return slot.draw;
	}
	if (slot.progress.load(std::memory_order_acquire) == Progress::Waiting) [[unlikely]] {
		const Common::LongFrames::Scope waiting(Common::LongFrames::Part::DrawThreads);
		const auto start = std::chrono::steady_clock::now();
		while (slot.progress.load(std::memory_order_acquire) == Progress::Waiting) Pause();
		const auto waited = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                              std::chrono::steady_clock::now() - start)
		                                              .count());
		auto& stats = PerfDiag::GetStats();
		stats.run_waits.fetch_add(1, std::memory_order_relaxed);
		stats.run_wait_ns.fetch_add(waited, std::memory_order_relaxed);
		PerfDiag::RecordPeak(stats.run_wait_peak, waited);
	}
	return slot.draw;
}

void DrawRuns::CountSame(const NotedDraw& draw, const NotedDraw& before) {
	if (!draw.ready || !before.ready) {
		return;
	}
	const auto count = [](bool pixel, const PipelineCache::DrawTables::Stage& stage,
	                      const PipelineCache::DrawTables::Stage& last) {
		const auto &a = stage.resources, &b = last.resources;
		const bool shader  = stage.module == last.module;
		const bool buffers = shader && a.buffers == b.buffers;
		const bool tables  = shader && a.flattened_srt == b.flattened_srt && a.gpu_srt_words == b.gpu_srt_words;
		CommandTimes::NoteSame(pixel, shader, buffers, tables,
		                       buffers && tables && a.images == b.images && a.samplers == b.samplers &&
		                           a.user_data == b.user_data);
	};
	count(false, draw.tables.vertex, before.tables.vertex);
	if (draw.state.ps_active && before.state.ps_active) {
		count(true, draw.tables.pixel, before.tables.pixel);
	}
}

void DrawRuns::CollectCounts() {
	EXIT_IF(!Empty());
	const std::scoped_lock lock {m_context.GetPipelineCache().Readers()};
	for (auto& finder: m_finders) {
		m_context.GetPipelineCache().AddCounts(*finder);
	}
}

void DrawRuns::CloseForReaders(uint64_t window) {
	// As often as the GPU thread uploads for them. More often would only make the guest's stores fault
	// again.
	auto before = m_closed_before.load(std::memory_order_relaxed);
	do {
		if (window < before) {
			return; // Also for a thread that comes late with an earlier window.
		}
	} while (!m_closed_before.compare_exchange_weak(before, window + 1u, std::memory_order_relaxed));
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// Off its core this thread would keep the others waiting for its locks.
	if (m_priority >= 2) {
		m_context.CloseWrittenPages();
	} else if (Common::Thread::SetCurrentPriorityHighest()) [[likely]] {
		m_context.CloseWrittenPages();
		ApplyWorkerPriority(m_priority);
	}
#else
	m_context.CloseWrittenPages();
#endif
}

void DrawRuns::LookUp(ShaderStageRuntime& stage, uint64_t window, PreparedBindings& bindings, bool finishes) const {
	m_context.GetRenderExecutor().LookUpAhead(stage, window, bindings, finishes);
	if (m_plants_difference && g_finish_buffers == 2) [[unlikely]] {
		for (auto& found: bindings.finished) found.info.offset += m_context.GetGraphics().StorageMinAlignment();
	}
	stage.ahead = &bindings;
}

DrawCount::ThreadTimes DrawRuns::TakeTimes() noexcept {
	DrawCount::ThreadTimes times {m_working.exchange(0, std::memory_order_relaxed),
	                              m_awake.exchange(0, std::memory_order_relaxed),
	                              m_asleep.exchange(0, std::memory_order_relaxed), m_threads.size()};
	if (m_stream != nullptr) {
		times.bytes          = m_stream->TakeBytes();
		times.blocks         = m_stream->BlocksInUse();
		times.all_blocks     = m_stream->BlockCount();
		times.blocks_on_card = m_stream->IsOnCard();
		times.ring_on_card   = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream).IsOnCard();
	}
	return times;
}

// The draw is recorded, or nobody will ask for it any more. What was recorded from its blocks is at most in this tick.
void DrawRuns::ReleaseStream(NotedDraw& draw) const noexcept {
	DrawStream::Release(draw.ahead.hold, m_context.GetCommandScheduler().CurrentTick());
	draw.look.done = draw.look.made = false; // For a draw that gets the slot and no thread.
}

bool DrawRuns::Prepare(uint64_t number, PipelineCache::Finder& finder, DrawStream::Writer* writer) const {
	auto& slot               = At(number);
	auto& draw               = slot.draw;
	auto& look               = draw.look;
	if (writer != nullptr) [[unlikely]] {
		look                    = {};
		draw.ahead.image_count  = draw.ahead.range_count = draw.ahead.read_count = 0;
		draw.ahead.uploads      = draw.ahead.clear_keys = draw.ahead.texels = draw.ahead.heap = false;
		// Before anything is looked at.
		const auto& work = m_context.GetBufferCache().GetWorkCounts();
		look.images      = ImageStamps::Count();
		look.card_writes = work.card_writes.load(std::memory_order_acquire);
		look.own_stores  = work.own_stores.load(std::memory_order_acquire);
		look.table       = m_context.GetBufferCache().PageTableChanges();
		look.section     = m_context.GetCommandScheduler().SectionCount();
		look.stores_made = m_stores_made.load(std::memory_order_acquire) >= draw.stores;
	}
	// Not while the GPU thread waits for this very draw.
	const auto looks_up      = [&] { return g_look_ahead != 0 && m_at.load(std::memory_order_relaxed) < number; };
	// A noted store that is still to come may go to one of the buffers.
	const bool finishes      = g_finish_buffers != 0 && g_front_copies != 2 &&
	                           m_stores_made.load(std::memory_order_acquire) >= draw.stores;
	draw.state.vertex_ranges  = nullptr;
	draw.state.vertex_buffers = nullptr;
	bool       by_address    = false;
	const auto reads         = [](const ShaderStageRuntime& stage) { return stage.module->info.info.uses_dma; };
	try {
		if (const auto* dispatch = std::get_if<DispatchArgs>(&draw.args)) {
			const auto& regs           = draw.shaders.GetCs();
			draw.compute               = {};
			draw.compute.async_compute = dispatch->async_compute;
			SetDispatchCounts(draw.compute, regs, dispatch->groups, dispatch->mode);
			draw.ready = m_context.GetPipelineCache().FindComputeProgram(regs, draw.place, finder,
			                                                             draw.tables, draw.compute);
			by_address = draw.ready && reads(draw.compute.stage);
			if (m_plants_difference && draw.ready) [[unlikely]] {
				draw.tables.vertex.resources.specialization_reads.emplace_back(0u, 0u); // Of no bytes.
			}
			if (draw.ready && m_describes) {
				auto&                     stage = draw.compute.stage;
				const ShaderStageRuntime* only  = &stage;
				DescribeBuffers(m_context.GetGraphics(), {&only, 1u}, stage, draw.vertex_stage_buffers);
				stage.buffer_ranges = &draw.vertex_stage_buffers;
			}
			if (draw.ready && looks_up()) LookUp(draw.compute.stage, draw.window, draw.vertex_bindings, finishes);
		} else {
			const bool found = m_context.GetPipelineCache().FindGraphicsPrograms(
			    {*draw.context, draw.user_config, draw.shaders}, draw.place, finder, draw.tables,
			    draw.state);
			by_address = found && (reads(draw.state.vertex_info[0].stage) ||
			                       (draw.state.ps_active && reads(draw.state.ps_input_info.stage)));
			if (found && m_describes) Describe(draw);
			if (found && looks_up()) {
				auto& pixel = draw.state.ps_input_info.stage;
				LookUp(draw.state.vertex_info[0].stage, draw.window, draw.vertex_bindings, finishes);
				if (draw.state.ps_active) LookUp(pixel, draw.window, draw.pixel_bindings, finishes);
				if (finishes) draw.finished_vertices.section = m_context.GetCommandScheduler().SectionCount();
				if (finishes && draw.state.vertex_ranges != nullptr &&
				    FinishVertexBuffers(m_context.GetBufferCache(), draw.state.vertex_info[0], draw.vertex_buffers,
				                        draw.finished_vertices)) {
					draw.state.vertex_buffers = &draw.finished_vertices;
				}
				if (writer != nullptr) [[unlikely]] {
					look.done = true;
					m_context.GetRenderExecutor().MakeRecipe(draw, *writer);
					if (look.made && m_plants_recipe != 0) [[unlikely]] {
						auto& recipe = draw.ahead.recipe;
						(m_plants_recipe == 1 ? recipe.count : recipe.push_data.dwords.back()) ^= 1u;
					}
				}
			}
			draw.ready = found;
		}
	} catch (const Common::CheckFailed&) {
		draw.ready = false; // The GPU thread comes to the same check.
		PerfDiag::RecordRunMiss(std::holds_alternative<DispatchArgs>(draw.args), PerfDiag::RunMiss::FailedCheck);
	}
	draw.miss = PerfDiag::t_run_miss;
	// From here on the GPU thread may give the slot to another draw.
	slot.progress.store(Progress::Done, std::memory_order_release);
	return by_address;
}

// The sizes depend on the memory map, whose changes FinishGraphicsPrograms notices.
void DrawRuns::Describe(NotedDraw& draw) const {
	auto&       state    = draw.state;
	auto&       vertex   = state.vertex_info[0].stage;
	auto&       pixel    = state.ps_input_info.stage;
	const auto& graphics = m_context.GetGraphics();
	const std::array<const ShaderStageRuntime*, 2> both {&vertex, &pixel};
	const auto stages = std::span {both}.first(state.ps_active ? 2u : 1u);
	DescribeBuffers(graphics, stages, vertex, draw.vertex_stage_buffers);
	if (state.ps_active) {
		DescribeBuffers(graphics, stages, pixel, draw.pixel_stage_buffers);
		pixel.buffer_ranges = &draw.pixel_stage_buffers;
	}
	vertex.buffer_ranges = &draw.vertex_stage_buffers;
	if (vertex.module->info.stage != ShaderType::Mesh) {
		DescribeVertexBuffers(state.vertex_info[0], draw.vertex_buffers);
		state.vertex_ranges = &draw.vertex_buffers;
	}
}

void DrawRuns::Work(const std::stop_token& stop, PipelineCache::Finder& finder, DrawStream::Writer* writer) {
	KYTY_PROFILER_THREAD("Thread_DrawRuns");
	ApplyWorkerPriority(m_priority);
	Common::t_checks_throw                  = true;
	LibKernel::Memory::t_reads_backing_only = true;
	auto& readers = m_context.GetPipelineCache().Readers();
	auto  idle    = std::chrono::steady_clock::now();
	// The time since the last call goes to the sum.
	auto  spend   = [since = idle](std::atomic<uint64_t>& sum) mutable {
		if (ImageStamps::s_on) [[unlikely]] {
			const auto now = std::chrono::steady_clock::now();
			sum.fetch_add(static_cast<uint64_t>(std::chrono::nanoseconds(now - since).count()), std::memory_order_relaxed);
			since = now;
		}
	};
	auto early = m_early_look != nullptr ? m_early_look->NewWorker() : EarlyLook::Worker {};
	while (!stop.stop_requested()) {
		auto       first = m_claimed.load(std::memory_order_relaxed);
		const auto end   = m_published.load(std::memory_order_acquire);
		if (first < end) {
			const auto last = std::min(end, first + m_batch_size);
			if (m_claimed.compare_exchange_weak(first, last, std::memory_order_acquire)) {
				spend(m_awake);
				std::optional<uint64_t> window; // Of a draw that reads by address.
				{
					const std::shared_lock lock {readers};
					for (auto draw = first; draw < last; ++draw) {
						const auto now = At(draw).draw.window;
						if (Prepare(draw, finder, writer)) window = now;
					}
				}
				if (window && g_close_for_readers) CloseForReaders(*window);
				idle = std::chrono::steady_clock::now();
				spend(m_working);
			}
			continue;
		}
		// It does not count as work: once it is done the thread sleeps as soon as without.
		if (m_early_look != nullptr && m_early_look->DoSome(early, [&] {
			    return m_claimed.load(std::memory_order_relaxed) < m_published.load(std::memory_order_acquire) ||
			           stop.stop_requested();
		    })) [[unlikely]] {
			spend(m_working);
			continue;
		}
		if (const auto waited = std::chrono::steady_clock::now() - idle; waited < m_spin_time) {
			if (waited < ShortWait) {
				for (int i = 0; i < 16; ++i) Pause();
			} else {
				std::this_thread::yield(); // The game's threads come first.
			}
			continue;
		}
		const auto wake = EarlyNotes::g_wake.load();
		EarlyNotes::g_sleeping.fetch_add(1);
		if (m_claimed.load() >= m_published.load() && !stop.stop_requested() &&
		    (m_early_look == nullptr || !m_early_look->HasWork())) {
			spend(m_awake);
			EarlyNotes::g_wake.wait(wake);
			spend(m_asleep);
		}
		EarlyNotes::g_sleeping.fetch_sub(1);
		idle = std::chrono::steady_clock::now();
	}
}

} // namespace Libs::Graphics
