#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_QUERYRESULTS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_QUERYRESULTS_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <span>

namespace Libs::Graphics {

class Buffer;
class BufferCache;
class CommandScheduler;
struct GraphicContext;

// The guest's occlusion queries, answered on the card: the counters of a begin or end are written by the card in
// the order of the packets, as any buffer that a shader writes. A dispatch right behind a query reads this
// frame's samples, and the GPU thread waits for nothing. gpuBackend.queriesOnCard=false leaves them to
// OcclusionQueries. GPU thread only.
class QueryResults {
public:
	QueryResults(GraphicContext& graphics, CommandScheduler& scheduler, BufferCache& cache);
	~QueryResults();
	KYTY_CLASS_NO_COPY(QueryResults);

	[[nodiscard]] bool Enabled() const noexcept { return m_pipeline != nullptr; }
	// Whether a guest query is open, so that a draw counts.
	[[nodiscard]] bool Open() const noexcept { return m_open != 0; }

	// In the pass of a draw while a query is open: the host query that counts its samples, or -1.
	[[nodiscard]] int32_t Begin(vk::CommandBuffer command);
	void                  End(vk::CommandBuffer command, int32_t query) const;

	// A PIXEL_PIPE_STAT_DUMP: begins dump to the results, ends 8 bytes into them. Ends the open pass.
	void Dump(uint64_t address);
	// The guest clears the results before each query. If the card wrote to their page, also only to those of
	// another query, so does this, in the order of the packets. Stores of the CPU would wait for the card, or be
	// kept as newer than the counters and hide them from the CPU. False if a plain store does.
	[[nodiscard]] bool Clear(uint64_t address, std::span<const uint32_t> words);

private:
	static constexpr uint32_t QueryCount = 16384; // Between two dumps. Past them a draw counts one sample.

	// State in gpu_query_results.comp.
	struct State {
		uint64_t total;
		uint64_t begun;
		uint64_t samples[2];
	};

	void Log(vk::CommandBuffer command);

	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	BufferCache&            m_cache;
	vk::QueryPool           m_pool     = nullptr;
	vk::PipelineLayout      m_layout   = nullptr;
	vk::Pipeline            m_pipeline = nullptr;
	vk::QueryControlFlags   m_control;
	std::unique_ptr<Buffer> m_counts; // Of the host queries.
	std::unique_ptr<Buffer> m_state;
	std::unique_ptr<Buffer> m_logged;
	uint32_t                m_open      = 0;
	uint32_t                m_uncounted = 0;
	uint64_t                m_begun     = 0; // Host queries.
	uint64_t                m_written   = 0; // Those of them in dumped counters.
	bool                    m_ready     = false;

	uint64_t                              m_ended     = 0; // Guest queries.
	uint64_t                              m_ended_log = 0;
	bool                                  m_logs      = false; // One is on its way.
	std::chrono::steady_clock::time_point m_log_time;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_QUERYRESULTS_H_
