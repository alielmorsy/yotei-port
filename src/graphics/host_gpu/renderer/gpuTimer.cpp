#include "graphics/host_gpu/renderer/gpuTimer.h"

#include "common/emulatorConfig.h"
#include "common/singleton.h"
#include "graphics/guest_gpu/command_processor/guestMarkers.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/dispatchFast.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/perfLog.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "kernel/memory.h"
#include "loader/runtimeLinker.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <optional>

namespace Libs::Graphics {

[[nodiscard]] static bool WantsLabels() {
	const char* value = std::getenv("KYTY_GPU_LABELS");
	const bool  env   = value != nullptr && value[0] != '\0' && value[0] != '0';
	return (env || Config::GetGpuBackendConfig().gpu_debug_labels) &&
	       VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdBeginDebugUtilsLabelEXT != nullptr;
}

GpuTimer::Mode& GpuTimer::Setting() {
	static Mode mode = [] {
		const char* value = std::getenv("KYTY_GPU_PROFILE");
		if (value != nullptr && value[0] != '\0' && value[0] != '0') {
			return value[0] == '2' ? Mode::Groups : Mode::Serial;
		}
		return Config::GetGpuBackendConfig().gpu_profile_groups ? Mode::Groups : Mode::Submissions;
	}();
	return mode;
}

bool& GpuTimer::TrueTimes() {
	static bool on = Config::GetGpuBackendConfig().true_card_times;
	return on;
}

GpuTimer::GpuTimer(CommandScheduler& scheduler)
    : m_scheduler(scheduler), m_mode(Setting()), m_labels(WantsLabels()),
      m_spans_wanted(m_labels || m_mode != Mode::Submissions),
      m_true_times(TrueTimes() && &scheduler == &scheduler.Context().GetCommandScheduler()) {}

GpuTimer::~GpuTimer() {
	for (const auto& lane: m_lanes) {
		m_scheduler.Graphics().device.destroyQueryPool(lane.pool, nullptr);
	}
	m_scheduler.Graphics().device.destroyQueryPool(m_patch_pool, nullptr);
	m_scheduler.Graphics().device.destroyQueryPool(m_written_pool, nullptr);
	m_scheduler.Graphics().device.destroyQueryPool(m_mark_pool, nullptr);
}

GpuTimer::Spent GpuTimer::SpentNs() {
	Spent spent {};
	for (size_t i = 0; i < spent.size(); ++i) {
		spent[i] = PerfDiag::GetStats().gpu_thread_ns[i].load(std::memory_order_relaxed);
	}
	return spent;
}

double GpuTimer::MsPerTick() const {
	return m_scheduler.Graphics().physical_device_properties.limits.timestampPeriod / 1e6;
}

vk::CommandBuffer GpuTimer::Buffer(Queue queue) const {
	return queue == Queue::Compute ? m_scheduler.ComputeState().Native() : m_scheduler.Buffer().Native();
}

bool GpuTimer::CreatePool(Lane& lane, uint32_t family, uint32_t blocks) {
	auto&      graphics = m_scheduler.Graphics();
	const auto families = graphics.physical_device.getQueueFamilyProperties();
	if (families[family].timestampValidBits < 64) {
		return false; // Shorter counters wrap.
	}
	const vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eTimestamp,
	                                    .queryCount = blocks * m_spans * 2};
	RequireVulkanSuccess(graphics.device.createQueryPool(&info, nullptr, &lane.pool),
	                     "create GPU timestamp queries");
	lane.blocks.resize(blocks);
	return true;
}

void GpuTimer::StartBlock(Lane& lane, vk::CommandBuffer command) {
	const auto first = FirstQuery(lane.next);
	command.resetQueryPool(lane.pool, first, m_spans * 2);
	command.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, lane.pool, first);
	if (&lane == &Graphics() && m_patch_pool != nullptr) [[unlikely]] {
		command.resetQueryPool(m_patch_pool, lane.next * PatchDraws, PatchDraws);
		command.resetQueryPool(m_written_pool, lane.next * PatchDraws, PatchDraws);
	}
	if (&lane == &Graphics() && m_mark_pool != nullptr) {
		command.resetQueryPool(m_mark_pool, lane.next * MarksPerBlock, MarksPerBlock);
	}
	lane.Next().spans.assign(1, {});
	lane.Next().patch_draws.clear();
	lane.Next().marks.clear();
	lane.Next().thread_spans.clear();
	lane.Next().pass_change = false;
	if (&lane == &Graphics()) lane.Next().chain = std::exchange(m_next_chain, {});
	lane.Next().compute = &lane == &Graphics() && m_scheduler.GuestQueue() != 0;
	lane.open = true;
}

void GpuTimer::BeginBuffer() {
	// Only the statistics, SubmitTrial and the guest's stamps need the times.
	if (!PerfDiag::g_enabled && g_submit_in_pass != 3 && !m_true_times) {
		return;
	}
	auto& lane = Graphics();
	if (m_spans == 0) {
		m_spans = m_mode != Mode::Submissions ? SpansPerRun : 1;
		if (!CreatePool(lane, m_scheduler.Graphics().queue_family, Blocks)) {
			m_spans = 0;
			return;
		}
		const vk::QueryPoolCreateInfo marks {.queryType  = vk::QueryType::eTimestamp,
		                                     .queryCount = Blocks * MarksPerBlock};
		RequireVulkanSuccess(m_scheduler.Graphics().device.createQueryPool(&marks, nullptr, &m_mark_pool),
		                     "create queries of the guest's stamps");
		if (m_mode == Mode::Groups && s_counts_stages) {
			using Bit = vk::QueryPipelineStatisticFlagBits;
			const vk::QueryPoolCreateInfo info {
			    .queryType  = vk::QueryType::ePipelineStatistics,
			    .queryCount = Blocks * PatchDraws,
			    .pipelineStatistics = Bit::eClippingInvocations | Bit::eClippingPrimitives |
			                          Bit::eFragmentShaderInvocations | Bit::eTessellationControlShaderPatches |
			                          Bit::eTessellationEvaluationShaderInvocations};
			RequireVulkanSuccess(m_scheduler.Graphics().device.createQueryPool(&info, nullptr, &m_patch_pool),
			                     "create queries of patches");
			const vk::QueryPoolCreateInfo written {.queryType  = vk::QueryType::eOcclusion,
			                                       .queryCount = info.queryCount};
			RequireVulkanSuccess(
			    m_scheduler.Graphics().device.createQueryPool(&written, nullptr, &m_written_pool),
			    "create queries of written pixels");
		}
	}
	// The guest's stamps are corrected soon, so not only when the queries run out.
	if (lane.Next().tick != 0 || m_open_marks != 0) {
		Collect();
	}
	if (lane.Next().tick != 0) {
		m_skipped++;
		return;
	}
	StartBlock(lane, m_scheduler.Buffer().Native());
	s_between = 0;
	s_groups  = m_mode == Mode::Groups ? this : nullptr;
}

void GpuTimer::EndBuffer(bool waits, bool pass_change) {
	auto& lane = Graphics();
	if (!lane.open) {
		return;
	}
	lane.open = false;
	s_groups  = nullptr;
	m_scheduler.EndRendering();
	auto& block = lane.Next();
	m_scheduler.Buffer()
	    .Handle(PerfDiag::ComputeBarrier::Submit)
	    .writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, lane.pool, FirstQuery(lane.next) + 1);
	block.spans[0].between = std::exchange(s_between, 0u);
	block.tick             = m_scheduler.CurrentTick();
	block.waits            = waits;
	block.pass_change      = pass_change;
	block.submitted        = FrameChain::Now();
	if (PerfDiag::g_enabled) {
		PerfDiag::TakeGpuThreadSpans(block.thread_spans, block.submitted);
	} else {
		block.thread_spans.clear();
	}
	lane.Advance();
}

void GpuTimer::BeginAsync(vk::CommandBuffer command) {
	auto& lane = Compute();
	if (m_spans == 0 || m_async_untimed) {
		return;
	}
	if (lane.pool == nullptr && !CreatePool(lane, m_scheduler.Graphics().compute_queue_family, AsyncBlocks)) {
		m_async_untimed = true;
		return;
	}
	if (lane.Next().tick != 0) {
		Collect();
	}
	if (lane.Next().tick == 0) {
		StartBlock(lane, command);
	}
}

void GpuTimer::EndAsync(vk::CommandBuffer command, uint64_t tick) {
	auto& lane = Compute();
	if (!std::exchange(lane.open, false) || tick == 0) {
		return;
	}
	command.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, lane.pool, FirstQuery(lane.next) + 1);
	lane.Next().tick = tick;
	lane.Advance();
}

uint32_t GpuTimer::OpenSpan(uint64_t shader, bool compute, uint64_t number, bool joins, Queue queue) {
	if (m_labels) {
		char name[24];
		std::snprintf(name, sizeof(name), "0x%016llx", static_cast<unsigned long long>(shader));
		const auto text = g_guest_markers ? GuestMarkers::Current() + " " + name : std::string {name};
		vk::DebugUtilsLabelEXT label {};
		label.pLabelName = text.c_str();
		Buffer(queue).beginDebugUtilsLabelEXT(&label);
	}
	if (m_mode == Mode::Submissions) {
		return 0;
	}
	auto& lane = Of(queue);
	if (!lane.open) {
		m_untimed++;
		return 0;
	}
	auto& spans = lane.Next().spans;
	if (m_mode == Mode::Groups) {
		// Copies for dispatches on the compute queue are noted on the graphics queue, with those there.
		const auto& last    = spans.back();
		const bool  here    = queue == Queue::Graphics;
		const bool  another = last.uses.empty() || last.compute != compute || (here && s_between != 0) ||
		                      (compute ? !joins || (here && s_parted) : last.uses.back().number != number);
		if (another) {
			if (spans.size() >= m_spans) {
				m_untimed++;
				return 0;
			}
			BeginGroup(queue, shader, compute, number);
			return 0;
		}
		auto& uses = spans.back().uses;
		if (uses.back().shader == shader && uses.back().number == number) {
			uses.back().count++;
		} else {
			uses.push_back({shader, 1, number});
		}
		return 0;
	}
	if (spans.size() >= m_spans) {
		m_untimed++;
		return 0;
	}
	const auto index = static_cast<uint32_t>(spans.size());
	auto&      span  = spans.emplace_back();
	span.between     = std::exchange(s_between, 0u);
	span.compute     = compute;
	span.uses.push_back({shader, 1, number});
	if (g_guest_markers) [[unlikely]] {
		span.marker = GuestMarkers::Current();
	}
	Buffer(queue).writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, lane.pool,
	                             FirstQuery(lane.next) + index * 2);
	return index;
}

void GpuTimer::CloseSpan(uint32_t span, Queue queue) {
	if (m_labels) {
		Buffer(queue).endDebugUtilsLabelEXT();
	}
	if (span != 0) {
		const auto& lane = Of(queue);
		Buffer(queue).writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, lane.pool,
		                             FirstQuery(lane.next) + span * 2 + 1);
	}
}

uint32_t GpuTimer::BeginPatches(vk::CommandBuffer command, uint64_t shader, bool in_query,
                                std::vector<GpuProfile::TargetLoad> loads) {
	auto& lane = Graphics();
	if (m_patch_pool == nullptr || !lane.open || lane.Next().patch_draws.size() == PatchDraws) [[likely]] {
		return NoQuery;
	}
	auto&       draws    = lane.Next().patch_draws;
	const auto  query    = lane.next * PatchDraws + static_cast<uint32_t>(draws.size());
	const auto& viewport = m_scheduler.Buffer().GetRegisters().GetScreenViewport().viewports[0];
	const auto  size     = [](float scale) { return static_cast<uint32_t>(std::lround(std::abs(scale) * 2.0f)); };
	draws.push_back({shader, !in_query, {size(viewport.xscale), size(viewport.yscale)}, std::move(loads)});
	command.beginQuery(m_patch_pool, query, {});
	if (!in_query) {
		command.beginQuery(m_written_pool, query, vk::QueryControlFlagBits::ePrecise);
	}
	return query;
}

void GpuTimer::EndPatches(vk::CommandBuffer command, uint32_t query) {
	if (query != NoQuery) [[unlikely]] {
		if (Graphics().Next().patch_draws.back().counts_writes) {
			command.endQuery(m_written_pool, query);
		}
		command.endQuery(m_patch_pool, query);
	}
}

void GpuTimer::NoteGroup() {
	if (s_between == 0) {
		BeginGroup(Queue::Graphics, 0, false, 0); // Ends the group before the copies.
	} else {
		Graphics().Next().spans.back().detail += std::exchange(s_detail, {});
	}
}

// Without a shader: of copies. The barrier before it is recorded, so its timestamp comes when the work before
// is done.
void GpuTimer::BeginGroup(Queue queue, uint64_t shader, bool compute, uint64_t number) {
	auto& lane  = Of(queue);
	auto& spans = lane.Next().spans;
	if (spans.size() >= m_spans) {
		s_detail.clear();
		return;
	}
	const auto index = static_cast<uint32_t>(spans.size());
	auto&      group = spans.emplace_back();
	group.compute    = compute;
	group.cause      = std::exchange(s_cause, PerfDiag::ComputeBarrier::Count);
	group.queue      = m_scheduler.GuestQueue();
	group.detail     = std::exchange(s_detail, {});
	if (queue == Queue::Graphics) {
		group.between = std::exchange(s_between, 0u);
		s_parted      = false;
	}
	if (shader != 0) {
		group.uses.push_back({shader, 1, number});
		if (g_guest_markers) {
			group.marker = GuestMarkers::Current();
			group.detail += " \"" + group.marker + "\"";
		}
	}
	Buffer(queue).writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, lane.pool,
	                             FirstQuery(lane.next) + index + 1);
}

// First the buffer: tick, microseconds without work before it, own microseconds. Then its groups:
// microseconds until the next, kind (C copies, D dispatches, R draws), guest queue, cause of the
// barrier and work before it, and shader*times/number of each use.
void GpuTimer::ListGroups(const Block& block, const std::vector<uint64_t>& times) const {
	PerfLog::WriteLater([tick = block.tick, spans = block.spans, times, last_end = m_last_end,
	                     period = MsPerTick() * 1e3] {
		const auto us = [&](uint64_t from, uint64_t to) {
			return to > from ? static_cast<double>(to - from) * period : 0.0;
		};
		std::string text = std::format("GROUPS {} {:.1f} {:.1f}\n", tick, us(last_end, times[0]),
		                               us(times[0], times[1]));
		for (size_t i = 1; i < spans.size(); ++i) {
			const auto& span  = spans[i];
			const auto  end   = i + 1 < spans.size() ? times[i + 2] : times[1];
			const auto  cause = static_cast<size_t>(span.cause);
			text += std::format(" {:.1f} {} q{} {} {:x}", us(times[i + 1], end),
			                    span.uses.empty() ? 'C' : (span.compute ? 'D' : 'R'), span.queue,
			                    cause < PerfDiag::kComputeBarrierNames.size()
			                        ? PerfDiag::kComputeBarrierNames[cause] : "-", span.between);
			for (const auto& use: span.uses) {
				text += std::format(" {:x}*{}/{}", use.shader, use.count, use.number);
			}
			text += span.detail;
			text += '\n';
		}
		return text;
	});
}

void GpuTimer::ReadTimes(Lane& lane, std::vector<uint64_t>& times) const {
	const auto spans = lane.Oldest().spans.size();
	times.resize(m_mode == Mode::Groups ? spans + 1 : spans * 2);
	RequireVulkanSuccess(m_scheduler.Graphics().device.getQueryPoolResults(
	                         lane.pool, FirstQuery(lane.oldest), static_cast<uint32_t>(times.size()),
	                         times.size() * sizeof(uint64_t), times.data(), sizeof(uint64_t),
	                         vk::QueryResultFlagBits::e64),
	                     "read GPU timestamps");
}

void GpuTimer::CollectSpans(Queue queue, const Block& block, const std::vector<uint64_t>& times,
                            uint64_t done) {
	const auto until = [&](uint64_t time) {
		const auto ticks = time > done ? time - done : 0;
		done += ticks;
		return ticks;
	};
	const auto& spans  = block.spans;
	const bool  groups = m_mode == Mode::Groups;
	if (groups && spans.size() > 1) {
		m_profile.AddBetween(queue, 0, until(times[2])); // Barriers before the first group.
	}
	for (size_t i = 1; i < spans.size(); ++i) {
		const auto& span = spans[i];
		if (!groups) {
			m_profile.AddBetween(queue, span.between, until(times[i * 2]));
		}
		const bool last = i + 1 == spans.size();
		const auto own  = until(!groups ? times[i * 2 + 1] : last ? times[1] : times[i + 2]);
		if (span.uses.empty()) {
			m_profile.AddBetween(queue, spans[last ? 0 : i + 1].between, own);
			continue;
		}
		m_profile.AddGroup(queue, span.compute, span.uses, own);
		if (g_guest_markers) {
			m_profile.AddMarker(span.marker, own);
		}
	}
	m_profile.AddBetween(queue, spans[0].between, until(times[1]));
}

void GpuTimer::CollectPatches() {
	const auto& lane  = Graphics();
	const auto& draws = lane.blocks[lane.oldest].patch_draws;
	if (draws.empty()) {
		return;
	}
	using Patches = GpuProfile::Patches;
	static_assert(sizeof(Patches) == 5 * sizeof(uint64_t)); // As many as the pool counts.
	std::vector<Patches> counted(draws.size());
	const auto           device = m_scheduler.Graphics().device;
	const auto           first  = lane.oldest * PatchDraws;
	RequireVulkanSuccess(device.getQueryPoolResults(
	                         m_patch_pool, first, static_cast<uint32_t>(counted.size()),
	                         counted.size() * sizeof(Patches), counted.data(), sizeof(Patches),
	                         vk::QueryResultFlagBits::e64),
	                     "read queries of patches");
	for (uint32_t i = 0; i < draws.size(); ++i) {
		std::optional<uint64_t> written;
		if (draws[i].counts_writes) {
			RequireVulkanSuccess(device.getQueryPoolResults(m_written_pool, first + i, 1, sizeof(uint64_t),
			                                                &written.emplace(), sizeof(uint64_t),
			                                                vk::QueryResultFlagBits::e64),
			                     "read queries of written pixels");
		}
		if (draws[i].loads.empty()) {
			m_profile.AddPatches(draws[i].shader, draws[i].area, counted[i], written);
		}
		for (const auto& load: draws[i].loads) {
			m_profile.AddTargetLoad(draws[i].shader, load, written);
		}
	}
}

void GpuTimer::CollectChain(const std::vector<uint64_t>& times, uint64_t idle_since) {
	const auto& block = Graphics().Oldest();
	const auto  ms    = [&](uint64_t ticks) { return static_cast<double>(ticks) * MsPerTick(); };
	m_chain_sums.AddSubmission(block.submitted, ms(times[0]));
	if (block.chain.awake != 0.0) {
		if (m_heights_done != 0.0) m_chain_sums.AddChain(block.chain, m_heights_done, ms(times[0]));
		m_heights_done = 0.0;
		m_pass_due.fill(true);
	}
	const auto& spans = block.spans;
	for (size_t i = 1; i < spans.size(); ++i) {
		for (const auto& use: spans[i].uses) {
			if (use.shader == FrameChain::Heights) {
				m_heights_done = ms(i + 1 < spans.size() ? times[i + 2] : times[1]);
			}
			for (size_t pass = 0; pass < m_pass_due.size(); ++pass) {
				if (use.shader == FrameChain::Passes[pass] && std::exchange(m_pass_due[pass], false)) {
					m_chain_sums.AddPass(pass, block.submitted, ms(idle_since));
				}
			}
		}
	}
}

void GpuTimer::CollectMarks(uint64_t begin, uint64_t end) {
	const auto& lane  = Graphics();
	const auto& block = lane.blocks[lane.oldest];
	const auto& marks = block.marks;
	// Time in which the card had nothing to do, as it waited for this program, is not counted.
	m_work.Begin(begin, block.compute);
	if (marks.empty()) [[likely]] {
		(void)m_work.Reach(end);
		return;
	}
	std::array<uint64_t, MarksPerBlock> times {};
	RequireVulkanSuccess(m_scheduler.Graphics().device.getQueryPoolResults(
	                         m_mark_pool, lane.oldest * MarksPerBlock, static_cast<uint32_t>(marks.size()),
	                         marks.size() * sizeof(uint64_t), times.data(), sizeof(uint64_t),
	                         vk::QueryResultFlagBits::e64),
	                     "read queries of the guest's stamps");
	for (size_t i = 0; i < marks.size(); ++i) {
		const auto time = std::min(times[i], end);
		if (marks[i] == ToGraphics || marks[i] == ToCompute) {
			m_work.Change(time, marks[i] == ToCompute);
		} else {
			m_clock.Measured(marks[i], GuestTicks(m_work.Reach(time)));
		}
	}
	(void)m_work.Reach(end);
	m_open_marks -= marks.size();
	m_new_marks = true;
}

// To 100 MHz.
uint64_t GpuTimer::GuestTicks(uint64_t device_ticks) const {
	return static_cast<uint64_t>(static_cast<double>(device_ticks) * MsPerTick() * 1e5);
}

void GpuTimer::WriteMark(uint64_t mark) {
	auto& lane = Graphics();
	if (!lane.open || lane.Next().marks.size() == MarksPerBlock) [[unlikely]] {
		return;
	}
	auto& marks = lane.Next().marks;
	// A mark alone is nothing to submit a buffer for.
	m_scheduler.OpenHandle().writeTimestamp(
	    vk::PipelineStageFlagBits::eBottomOfPipe, m_mark_pool,
	    lane.next * MarksPerBlock + static_cast<uint32_t>(marks.size()));
	marks.push_back(mark);
	m_open_marks++;
}

void GpuTimer::BeginGuestList(bool compute) {
	WriteMark(compute ? ToCompute : ToGraphics);
}

// The size that Ghost of Yotei has chosen for its particles: 0 full, 1 half, 2 quarter. -1 if it is not
// version 02.002.000, whose address this is, or cannot be read.
static int GameParticleLevel() {
	static const uint64_t address = []() -> uint64_t {
		std::string title, version;
		if (!Loader::SystemContentParamSfoGetString("TITLE_ID", &title) || title != "PPSA26344" ||
		    !Loader::SystemContentParamSfoGetString("APP_VER", &version) || version != "02.002.000") {
			return 0;
		}
		auto*       linker  = Common::Singleton<Loader::RuntimeLinker>::Instance();
		const auto* program = linker->FindProgramByAddr(linker->GetEntry());
		return program != nullptr ? program->base_vaddr + 0x6b7b530u : 0;
	}();
	uint32_t level = 0;
	return address != 0 && LibKernel::Memory::TryReadHost(address, &level, sizeof(level)) && level <= 2
	           ? static_cast<int>(level)
	           : -1;
}

uint64_t GpuTimer::GuestStamp(uint64_t address, uint64_t now) {
	auto& lane = Graphics();
	if (!m_true_times && !lane.open) [[likely]] {
		return now;
	}
	uint64_t   number = 0;
	const auto value  = m_clock.Stamp(address, now, number, m_true_times,
	                                 PerfDiag::g_enabled && m_true_times ? GameParticleLevel() : -1);
	WriteMark(number);
	return m_true_times ? value : now;
}

std::vector<CardClock::Correction> GpuTimer::TakeCorrections(uint64_t now) {
	if (!std::exchange(m_new_marks, false)) [[likely]] {
		return {};
	}
	auto corrections = m_clock.TakeCorrections(now);
	if (!m_true_times) {
		corrections.clear();
	}
	return corrections;
}

void GpuTimer::Collect() {
	auto&                 lane = Graphics();
	std::vector<uint64_t> times;
	for (; lane.Oldest().tick != 0 && m_scheduler.IsFree(lane.Oldest().tick); lane.DropOldest()) {
		const auto& block = lane.Oldest();
		ReadTimes(lane, times);
		if (m_mode == Mode::Groups) [[unlikely]] {
			CollectPatches();
			constexpr uint32_t BuffersPerList = 400; // About five frames, at every tenth statistics.
			if (m_prints % 10 == 9 && m_listed < BuffersPerList) {
				m_listed++;
				ListGroups(block, times);
			}
		}
		const auto idle_since = m_last_end;
		// A submission can start before the last one ends, so count the overlap once.
		const auto begin = std::max(times[0], m_last_end);
		const auto worked = times[1] > begin ? times[1] - begin : 0;
		m_busy += worked;
		CollectMarks(begin, times[1]);
		const auto begin_ms = static_cast<double>(times[0]) * MsPerTick();
		m_host_offset       = std::max(m_host_offset, block.submitted - begin_ms);
		if (idle_since != 0) {
			const auto idle_ms = static_cast<double>(idle_since) * MsPerTick();
			if (block.pass_change) {
				m_pass_change_lead_sum += idle_ms - block.submitted;
				m_pass_change_measured++;
			}
			if (times[0] > idle_since) {
				m_gaps++;
				if (PerfDiag::g_enabled && m_pending_gaps.size() < MaxPendingGaps) {
					const auto first = m_pending_spans.size();
					m_pending_spans.insert(m_pending_spans.end(), block.thread_spans.begin(),
					                       block.thread_spans.end());
					m_pending_gaps.push_back({.input = {.idle_card_ms  = idle_ms,
					                                    .begin_card_ms = begin_ms,
					                                    .host_offset   = 0.0,
					                                    .submitted_ms  = block.submitted,
					                                    .waits         = block.waits},
					                          .span_first = first,
					                          .span_count = block.thread_spans.size()});
				}
			}
		}
		m_last_end = std::max(m_last_end, times[1]);
		m_buffers++;
		if (m_mode == Mode::Groups) [[unlikely]] {
			CollectChain(times, idle_since);
		}
		if (m_mode != Mode::Submissions) [[unlikely]] {
			CollectSpans(Queue::Graphics, block, times, begin);
		}
		if (Compute().pool != nullptr) [[unlikely]] {
			CollectAsync(block, times[0], times[1], idle_since);
		}
	}
}

// After the graphics part of a tick, which is done with both parts: what earlier compute work ran beside
// it, then the compute part, which began after it.
void GpuTimer::CollectAsync(const Block& block, uint64_t begin, uint64_t end, uint64_t idle_since) {
	std::erase_if(m_async_spans, [&](const auto& span) { return span.second <= idle_since; });
	const auto counted = std::max(begin, idle_since);
	for (const auto& [first, last]: m_async_spans) {
		const auto from = std::max(first, counted);
		const auto to   = std::min(last, end);
		m_async_beside += to > from ? to - from : 0;
	}
	if (block.waits && begin > idle_since) {
		m_async_waited += begin - idle_since;
	}
	auto& lane = Compute();
	while (lane.Oldest().tick != 0 && lane.Oldest().tick < block.tick) {
		lane.DropOldest(); // The graphics part of that tick was not timed.
	}
	if (lane.Oldest().tick != block.tick) {
		return;
	}
	std::vector<uint64_t> times;
	ReadTimes(lane, times);
	const auto before = m_async_spans.empty() ? 0 : m_async_spans.back().second;
	const auto after  = std::max(end, before);
	m_async_busy += times[1] - times[0];
	m_async_change += times[0] > after ? times[0] - after : 0;
	if (m_mode != Mode::Submissions) [[unlikely]] {
		CollectSpans(Queue::Compute, lane.Oldest(), times, times[0]);
	}
	m_async_spans.emplace_back(times[0], times[1]);
	lane.DropOldest();
}

// busy above is that of the graphics queue. The card's is the sum of both without what ran side by side.
void GpuTimer::PrintAsync(FILE* out, double frames) {
	if (!m_scheduler.Graphics().async_compute) {
		return;
	}
	const auto ms = [&](uint64_t ticks) { return static_cast<double>(ticks) * MsPerTick() / frames; };
	auto&      stats = PerfDiag::GetStats();
	const auto take  = [&](PerfDiag::Counter& value) {
		return static_cast<double>(value.exchange(0, std::memory_order_relaxed)) / frames;
	};
	const auto signals = take(stats.async_signals);
	const auto held    = take(stats.async_signal_ns) / 1e6;
	const auto passed  = take(stats.async_barrier_waits);
	const auto early   = take(stats.async_idle_releases);
	std::fprintf(out,
	             "  ASYNC_COMPUTE per frame: submits=%.2f dispatches=%.1f busy=%.2f ms, %.2f of it beside "
	             "graphics work | change of queue %.3f ms | graphics waited %.2f ms, asked by: page table "
	             "%.2f, same guest queue %.2f, copy %.2f | signals held %.2f, %.2f ms each | waits made barriers %.2f, "
	             "stores released early while idle %.2f | submissions within a list for pages waited for once %.2f, "
	             "left out %.2f\n",
	             take(stats.async_submits), take(stats.async_dispatches), ms(m_async_busy),
	             ms(m_async_beside), ms(m_async_change), ms(m_async_waited),
	             take(stats.async_waits[static_cast<size_t>(PerfDiag::AsyncWait::Table)]),
	             take(stats.async_waits[static_cast<size_t>(PerfDiag::AsyncWait::Queue)]),
	             take(stats.async_waits[static_cast<size_t>(PerfDiag::AsyncWait::Copy)]), signals,
	             signals != 0.0 ? held / signals : 0.0, passed, early, take(stats.list_submits),
	             take(stats.list_submits_left));
	std::fprintf(out, "  COMPUTE_LISTS per frame, of the guest's compute queues: moved %.2f",
	             take(stats.compute_lists[0]));
	for (size_t i = 1; i < stats.compute_lists.size(); ++i) {
		if (const auto lists = take(stats.compute_lists[i]); lists != 0.0) {
			std::fprintf(out, ", stayed for %s %.2f", PerfDiag::kComputeStayNames[i], lists);
		}
	}
	std::fprintf(out, "\n");
	const auto beside = std::min(m_async_beside, m_async_busy);
	std::fprintf(out, "  CARD_BUSY with both queues: %.2f ms/frame | graphics alone %.2f, compute alone %.2f\n",
	             ms(m_busy + m_async_busy - beside), ms(m_busy - std::min(beside, m_busy)),
	             ms(m_async_busy - beside));
	m_async_busy = m_async_beside = m_async_change = m_async_waited = 0;
}

// Of what is not printed yet, with both queues.
double GpuTimer::BusyMs() const {
	return static_cast<double>(m_busy + m_async_busy - std::min(m_async_beside, m_async_busy)) * MsPerTick();
}

double GpuTimer::CardBusyMs() {
	if (m_spans != 0) {
		Collect();
	}
	return m_busy_printed_ms + BusyMs();
}

void GpuTimer::Print(FILE* out, double seconds, uint64_t frames) {
	if (m_spans == 0) {
		return;
	}
	Collect();
	m_prints++;
	m_listed        = 0;
	const auto busy = static_cast<double>(m_busy) * MsPerTick();
	std::fprintf(out,
	             "  GPU_TIME: busy=%.1f ms/s (%.1f ms/frame) | submits=%.1f/s (avg %.2f ms/submit) | "
	             "untimed=%llu\n",
	             busy / seconds, frames != 0 ? busy / static_cast<double>(frames) : 0.0,
	             static_cast<double>(m_buffers) / seconds,
	             m_buffers != 0 ? busy / static_cast<double>(m_buffers) : 0.0,
	             static_cast<unsigned long long>(m_skipped));
	const auto  per     = static_cast<double>(std::max<uint64_t>(frames, 1));
	if (m_host_offset > std::numeric_limits<double>::lowest() / 2.0) {
		for (auto& pending: m_pending_gaps) {
			pending.input.host_offset = m_host_offset;
			const auto booked = BookGap(
			    pending.input,
			    std::span {m_pending_spans}.subspan(pending.span_first, pending.span_count));
			m_gap_compute += booked.compute;
			m_gap_recorded += booked.recorded;
			m_gap_handover += booked.handover;
			for (size_t i = 0; i < m_gap_spent.size(); ++i) {
				m_gap_spent[i] += booked.spent[i];
			}
		}
	}
	m_pending_gaps.clear();
	m_pending_spans.clear();
	const auto  spent   = SpentNs();
	const auto  before  = std::exchange(m_spent_printed, spent);
	const auto  all     = [&] {
		double sum = m_gap_compute + m_gap_recorded + m_gap_handover;
		for (const auto part: m_gap_spent) sum += part;
		return sum;
	}();
	// What the GPU thread did in a gap is taken from the shares in the whole recording of what ended it.
	std::fprintf(out,
	             "  CARD_GAPS per frame, graphics queue: %.1f, together %.2f ms: waiting for the compute queue "
	             "%.2f, recording what came next %.2f, on its way %.2f",
	             static_cast<double>(m_gaps) / per, all / per, m_gap_compute / per, m_gap_recorded / per,
	             m_gap_handover / per);
	constexpr std::array names {"without a list", "all lists stopped", "waiting inside a packet",
	                            "serving other threads"};
	static_assert(names.size() == std::tuple_size_v<Spent>);
	for (size_t i = 0; i < names.size(); ++i) {
		std::fprintf(out, ", GPU thread %s %.2f", names[i], m_gap_spent[i] / per);
	}
	std::fprintf(out, " | GPU thread in all:");
	for (size_t i = 0; i < names.size(); ++i) {
		std::fprintf(out, "%s %s %.2f ms", i == 0 ? "" : ",", names[i],
		             static_cast<double>(spent[i] - before[i]) / 1e6 / per);
	}
	if (m_pass_change_measured != 0 && m_host_offset > std::numeric_limits<double>::lowest() / 2.0) {
		std::fprintf(out, " | at a change of pass %.2f, %.2f ms before the card ran dry",
		             static_cast<double>(m_pass_change_measured) / per,
		             m_pass_change_lead_sum / static_cast<double>(m_pass_change_measured) + m_host_offset);
	}
	std::fprintf(out, "\n");
	std::fputs(m_chain_sums.Text().c_str(), out);
	std::fputs(m_clock.Text(frames, m_true_times, GuestTicks(m_work.TakeLists())).c_str(), out);
	m_gap_spent            = {};
	m_gap_compute          = m_gap_recorded = m_gap_handover = 0;
	m_gaps                 = 0;
	m_host_offset          = std::numeric_limits<double>::lowest();
	m_pass_change_lead_sum = 0.0;
	m_pass_change_measured = 0;
	m_busy_printed_ms += BusyMs();
	if (m_mode != Mode::Submissions) [[unlikely]] {
		m_profile.AddBusy(m_busy, m_async_busy, std::min(m_async_beside, m_async_busy));
		m_profile.AddFrames(frames, seconds);
	}
	PrintAsync(out, per);
	// Over some statistics together, as the groups of single frames differ.
	constexpr uint32_t PrintsPerProfile = 5;
	if (!m_profile.Empty() && (m_mode == Mode::Serial || m_prints % PrintsPerProfile == 0)) [[unlikely]] {
		std::fputs(m_profile.Text(MsPerTick()).c_str(), out);
		std::fprintf(out, "    %llu draws and dispatches were left out for lack of queries\n",
		             static_cast<unsigned long long>(m_untimed));
		m_profile = {};
		m_untimed = 0;
	}
	m_busy = m_buffers = m_skipped = 0;
}

} // namespace Libs::Graphics
