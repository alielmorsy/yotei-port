#include "graphics/host_gpu/renderer/queryResults.h"

#include "common/emulatorConfig.h"
#include "gpu_blit_shaders/gpu_query_results_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/perfDiag.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace Libs::Graphics {

namespace {

constexpr uint64_t SlotSize = uint64_t {OCCLUSION_QUERY_DBS} * 2 * sizeof(uint64_t);

// Push in gpu_query_results.comp.
struct Params {
	uint64_t counts;
	uint64_t state;
	uint64_t slot;
	uint32_t first;
	uint32_t count;
	uint32_t uncounted;
	uint32_t begins;
};
static_assert(sizeof(Params) == 40);

} // namespace

QueryResults::QueryResults(GraphicContext& graphics, CommandScheduler& scheduler, BufferCache& cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_cache(cache) {
	if (!graphics.occlusion_queries_enabled || !Config::GetGpuBackendConfig().queries_on_card) {
		return;
	}
	const vk::QueryPoolCreateInfo pool {.queryType = vk::QueryType::eOcclusion, .queryCount = QueryCount};
	RequireVulkanSuccess(graphics.device.createQueryPool(&pool, nullptr, &m_pool), "create query result pool");
	if (graphics.occlusion_query_precise_enabled) {
		m_control = vk::QueryControlFlagBits::ePrecise;
	}
	constexpr auto usage = AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress;
	m_counts = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0, usage,
	                                    uint64_t {QueryCount} * sizeof(uint64_t));
	m_state  = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0, usage, sizeof(State));
	if (PerfDiag::g_enabled) {
		m_logged = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0, AllFlags, sizeof(State));
	}
	const vk::PushConstantRange  push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Params)};
	vk::PipelineLayoutCreateInfo layout {};
	layout.pushConstantRangeCount = 1;
	layout.pPushConstantRanges    = &push;
	RequireVulkanSuccess(graphics.device.createPipelineLayout(&layout, nullptr, &m_layout),
	                     "create query result pipeline layout");
	m_pipeline = CreateComputePipeline(graphics.device, GPU_QUERY_RESULTS_SPV, m_layout,
	                                   "create query result pipeline");
}

QueryResults::~QueryResults() {
	if (m_pool) {
		m_graphics.device.destroyPipeline(m_pipeline, nullptr);
		m_graphics.device.destroyPipelineLayout(m_layout, nullptr);
		m_graphics.device.destroyQueryPool(m_pool, nullptr);
	}
}

int32_t QueryResults::Begin(vk::CommandBuffer command) {
	if (m_begun - m_written == QueryCount) [[unlikely]] {
		m_uncounted++;
		return -1;
	}
	const auto query = static_cast<uint32_t>(m_begun++ % QueryCount);
	command.beginQuery(m_pool, query, m_control);
	return static_cast<int32_t>(query);
}

void QueryResults::End(vk::CommandBuffer command, int32_t query) const {
	if (query >= 0) [[likely]] {
		command.endQuery(m_pool, static_cast<uint32_t>(query));
	}
}

// shortcut: each dump is a dispatch behind barriers of its own. Fine for a few queries per frame; a game with
// thousands needs them gathered up to the next command that could read one.
void QueryResults::Dump(uint64_t address) {
	const bool     begins = (address & 8u) == 0;
	const uint64_t slot   = address & ~uint64_t {8};
	if (begins) {
		m_open++;
	} else if (m_open != 0) {
		m_open--;
	}

	// To the cache it is a write like a shader's: what the CPU stored there before goes up first, later uses of the
	// bytes find them in the buffer, and the CPU gets them by a readback, if it asks.
	const PerfDiag::ScopedWriter writer(PerfDiag::Writer::Fill);
	m_cache.NoteWriteToImages(slot, SlotSize);
	const auto [buffer, offset] = m_cache.ObtainBuffer(slot, SlotSize, true);

	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.SyncAll(PerfDiag::ComputeBarrier::Command);
	if (!m_ready) [[unlikely]] {
		m_ready = true;
		native.resetQueryPool(m_pool, 0, QueryCount);
		native.fillBuffer(m_state->Handle(), 0, sizeof(State), 0);
	}
	const Params params {.counts    = m_counts->BufferDeviceAddress(),
	                     .state     = m_state->BufferDeviceAddress(),
	                     .slot      = buffer->BufferDeviceAddress() + offset,
	                     .first     = static_cast<uint32_t>(m_written % QueryCount),
	                     .count     = static_cast<uint32_t>(m_begun - m_written),
	                     .uncounted = m_uncounted,
	                     .begins    = begins ? 1u : 0u};
	// They wrap around the pool at most once.
	for (uint32_t done = 0; done < params.count;) {
		const auto first = (params.first + done) % QueryCount;
		const auto count = std::min(params.count - done, QueryCount - first);
		// The card itself waits for the draws here, which are ahead in the same queue.
		native.copyQueryPoolResults(m_pool, first, count, m_counts->Handle(), first * sizeof(uint64_t),
		                            sizeof(uint64_t), vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait);
		native.resetQueryPool(m_pool, first, count);
		done += count;
	}
	const vk::MemoryBarrier copied {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                                .dstAccessMask = vk::AccessFlagBits::eShaderRead |
	                                                 vk::AccessFlagBits::eShaderWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
	                       vk::DependencyFlags {}, 1, &copied, 0, nullptr, 0, nullptr);
	native.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	native.pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), &params);
	native.dispatch(1, 1, 1);
	(void)command.SyncAll(PerfDiag::ComputeBarrier::Command); // For whatever reads the counters next.
	m_written   = m_begun;
	m_uncounted = 0;

	if (!begins) {
		m_ended++;
		// Ghost of Yotei asks in pairs: the samples it sees, then those there would be if nothing hid them.
		if (PerfDiag::g_enabled && !m_logs && m_ended % 2 == 0) [[unlikely]] {
			if (const auto now = std::chrono::steady_clock::now(); now - m_log_time >= std::chrono::seconds(10)) {
				m_log_time = now;
				Log(command.Handle());
			}
		}
	}
}

void QueryResults::Log(vk::CommandBuffer command) {
	m_logs = true;
	const vk::BufferCopy copy {0, 0, sizeof(State)};
	command.copyBuffer(m_state->Handle(), m_logged->Handle(), 1, &copy);
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eHostRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                        vk::DependencyFlags {}, 1, &barrier, 0, nullptr, 0, nullptr);
	m_scheduler.DeferOperation([this, queries = m_ended - m_ended_log] {
		State state {};
		m_logged->Invalidate(0, sizeof(state));
		std::memcpy(&state, m_logged->Mapped().data(), sizeof(state));
		std::fprintf(stderr, "QUERIES_ON_CARD: %llu queries since the last line, samples of the last two: %llu %llu\n",
		             static_cast<unsigned long long>(queries), static_cast<unsigned long long>(state.samples[1]),
		             static_cast<unsigned long long>(state.samples[0]));
		m_logs = false;
	});
	m_ended_log = m_ended;
}

bool QueryResults::Clear(uint64_t address, std::span<const uint32_t> words) {
	if (!Enabled() || words.size_bytes() != SlotSize || !GuestRange {address, SlotSize}.Valid() ||
	    !std::ranges::all_of(words, [](uint32_t word) { return word == 0; }) ||
	    !m_cache.IsRegionGpuModified(address, SlotSize)) {
		return false;
	}
	m_cache.FillBuffer(address, SlotSize, 0, false);
	return true;
}

} // namespace Libs::Graphics
