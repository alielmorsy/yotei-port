#include "graphics/host_gpu/renderer/occlusionQueries.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/perfDiag.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace Libs::Graphics {

// Queries no dump has read yet; past them a draw counts one sample.
constexpr uint32_t QUERY_COUNT = 16384;

OcclusionQueries::OcclusionQueries(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_scheduler(scheduler) {
	if (!graphics.occlusion_queries_enabled) {
		return;
	}
	m_device = graphics.device;
	const vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eOcclusion,
	                                    .queryCount = QUERY_COUNT};
	RequireVulkanSuccess(m_device.createQueryPool(&info, nullptr, &m_pool), "vkCreateQueryPool");
	m_device.resetQueryPool(m_pool, 0, QUERY_COUNT);
	m_results.resize(QUERY_COUNT);
	if (graphics.occlusion_query_precise_enabled) {
		m_control = vk::QueryControlFlagBits::ePrecise;
	}
}

OcclusionQueries::~OcclusionQueries() {
	if (m_pool) {
		m_device.destroyQueryPool(m_pool, nullptr);
	}
}

int32_t OcclusionQueries::BeginQuery(vk::CommandBuffer command) {
	if (m_begun - m_read == QUERY_COUNT) {
		m_uncounted++;
		return -1;
	}
	const auto query = static_cast<uint32_t>(m_begun++ % QUERY_COUNT);
	command.beginQuery(m_pool, query, m_control);
	return static_cast<int32_t>(query);
}

void OcclusionQueries::Dump(uint64_t address) {
	// Begins dump to the results, ends 8 bytes into them.
	if ((address & 8u) == 0) {
		m_open++;
	} else if (m_open != 0) {
		m_open--;
	}
	m_dumps.push_back({address, m_scheduler.CurrentTick(), m_begun, m_uncounted});
}

// KYTY_LATE_QUERIES=0 waits for the card before the guest gets the counters of a query. Otherwise
// it gets the samples of the newest finished query in the same place of a frame, a frame or two
// old. The wait stopped the command processor for 6 ms and more in four of ten frames of Ghost of
// Yotei, which asks about once a frame.
static const bool g_late_queries = [] {
	const char* value = std::getenv("KYTY_LATE_QUERIES");
	return value == nullptr || value[0] != '0';
}();

void OcclusionQueries::ReadResults(uint64_t last) {
	// The unread queries wrap around the pool at most once.
	for (uint64_t read = m_read; read < last;) {
		const auto first = static_cast<uint32_t>(read % QUERY_COUNT);
		const auto count =
		    static_cast<uint32_t>(std::min<uint64_t>(last - read, QUERY_COUNT - first));
		RequireVulkanSuccess(
		    m_device.getQueryPoolResults(m_pool, first, count, count * sizeof(uint64_t),
		                                 m_results.data() + first, sizeof(uint64_t),
		                                 vk::QueryResultFlagBits::e64),
		    "vkGetQueryPoolResults");
		m_device.resetQueryPool(m_pool, first, count);
		read += count;
	}
}

void OcclusionQueries::TakeLate(bool all) {
	size_t done = 0;
	while (done < m_late.size() && (all || m_scheduler.IsFinished(m_late[done].tick))) {
		done++;
	}
	if (done == 0) {
		return;
	}
	if (!all) {
		ReadResults(m_late[done - 1].last);
	}
	for (size_t i = 0; i < done; ++i) {
		const auto& query   = m_late[i];
		uint64_t    samples = 0;
		for (; m_read < query.last; m_read++) {
			samples += m_read >= query.first ? m_results[m_read % QUERY_COUNT] : 0;
		}
		m_known[query.place]    = samples;
		m_is_known[query.place] = true;
		m_taken++;
		m_other_side += (samples == 0) != (query.given == 0) ? 1 : 0; // Visible against hidden.
	}
	m_late.erase(m_late.begin(), m_late.begin() + static_cast<ptrdiff_t>(done));
}

bool OcclusionQueries::PublishLate() {
	if (!g_late_queries || m_uncounted != 0 || m_dumps.size() % 2 != 0 || m_late.size() > 32) {
		return false;
	}
	const auto pairs = static_cast<uint32_t>(m_dumps.size() / 2);
	if (m_place + pairs > MaxPlaces) {
		return false;
	}
	for (uint32_t i = 0; i < pairs; ++i) {
		const auto &begin = m_dumps[2 * i], &end = m_dumps[2 * i + 1];
		if ((begin.address & 8u) != 0 || end.address != begin.address + 8u ||
		    !m_is_known[m_place + i]) {
			return false;
		}
	}
	for (uint32_t i = 0; i < pairs; ++i, ++m_place) {
		const auto &begin = m_dumps[2 * i], &end = m_dumps[2 * i + 1];
		const auto  given = m_known[m_place];
		WriteZPassCounters(reinterpret_cast<volatile uint64_t*>(begin.address), m_samples, true);
		m_samples += given;
		WriteZPassCounters(reinterpret_cast<volatile uint64_t*>(end.address), m_samples, false);
		m_late.push_back({end.tick, begin.queries, end.queries, m_place, given});
	}
	m_given += pairs;
	m_age_sum += m_late.size();
	m_dumps.clear();
	return true;
}

void OcclusionQueries::PublishDumps() {
	TakeLate(false);
	if (!PublishLate()) {
		m_waited++;
		const auto last = m_dumps.back().queries;
		if (last != m_read || !m_late.empty()) {
			m_scheduler.Wait(m_dumps.back().tick);
			ReadResults(last);
			TakeLate(true);
		}
		uint64_t begun = 0;
		for (const auto& dump: m_dumps) {
			for (; m_read < dump.queries; m_read++) {
				m_samples += m_results[m_read % QUERY_COUNT];
			}
			const bool begin = (dump.address & 8u) == 0;
			WriteZPassCounters(reinterpret_cast<volatile uint64_t*>(dump.address),
			                   m_samples + dump.uncounted, begin);
			if (begin) {
				begun = m_samples;
			} else if (m_place < MaxPlaces) {
				m_known[m_place]    = m_samples - begun;
				m_is_known[m_place] = true;
				m_place++;
			}
		}
		m_dumps.clear();
	}
	if (PerfDiag::g_enabled && m_given + m_waited >= m_next_print) {
		m_next_print = m_given + m_waited + 1000;
		std::fprintf(
		    stderr,
		    "LATE_QUERIES: %llu given without a wait, %llu waited | %llu finished since, of them "
		    "%llu "
		    "hidden instead of visible or the reverse | on their way %.1f | samples now %llu %llu "
		    "%llu\n",
		    static_cast<unsigned long long>(m_given), static_cast<unsigned long long>(m_waited),
		    static_cast<unsigned long long>(m_taken), static_cast<unsigned long long>(m_other_side),
		    static_cast<double>(m_age_sum) / static_cast<double>(std::max<uint64_t>(m_given, 1)),
		    static_cast<unsigned long long>(m_known[0]),
		    static_cast<unsigned long long>(m_known[1]),
		    static_cast<unsigned long long>(m_known[2]));
	}
}

} // namespace Libs::Graphics
