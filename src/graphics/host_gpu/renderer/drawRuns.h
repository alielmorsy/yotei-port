#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRUNS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRUNS_H_

#include "common/common.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/drawCount.h"
#include "graphics/host_gpu/renderer/drawRecipe.h"
#include "graphics/host_gpu/renderer/drawStream.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"
#include "graphics/host_gpu/renderer/render.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <stop_token>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace Libs::Graphics {

class RenderContext;

struct DispatchArgs {
	uint32_t groups[3] {};
	uint32_t mode          = 0;
	bool     async_compute = false;
};
using NotedArgs = std::variant<DrawIndexArgs, DrawAutoArgs, DispatchArgs>;

// A draw or direct dispatch whose packet was read, but that is not recorded yet.
// Flushes and waits of the card between two noted draws. They end the draw window (BufferCache), but nothing
// waits for them here, so the run goes on.
struct NotedFlushes {
	uint32_t count   = 0;
	bool     compute = false; // One of them waits for dispatches.
};

// A label or another short store of the command processor between two noted draws, see
// CommandProcessor::NotesStore. It is made once the draws before it are recorded.
// A place in a run to go back to is noted as a store as well, see CommandProcessor::RunPoint. Its packet is a
// WAIT_REG_MEM that held when it was read, or null. Without one it does not end the draw window.
struct NotedStore {
	const uint32_t* packet = nullptr;
	GuestRange      range;      // Empty if it only gives the guest a signal.
	NotedFlushes    flushes;    // Between the draw or store before it and its packet.
	uint64_t        before = 0; // The number of the next draw noted.
	uint64_t        until  = 0; // Once made: draws from this number on were noted later.
	bool            point  = false;
};

// A list of compute registers that was read behind a flush while the dispatches before the flush were only noted.
// One of them may write the list. So once they are recorded the list is looked at again, and if it is not what was
// read, everything from there on is dropped and the packets are read anew from the list on.
struct EarlyList {
	static constexpr uint32_t MaxWords = 64, MaxBuffers = 4;

	struct Cursor {
		std::span<const uint32_t> commands;
		uint32_t                  offset = 0;
	};
	GuestRange                        range;
	std::array<uint32_t, MaxWords>    words {}; // As they were read.
	// What there was before its packet.
	HW::ComputeShaderInfo             shader;
	TableReadAhead::Place             place;
	std::array<Cursor, MaxBuffers>    buffers;
	uint32_t                          buffer_count = 0;
	NotedFlushes                      flushes; // Since the last dispatch or store.
	uint64_t                          before = 0; // The number of the next dispatch noted.
	uint64_t                          stores = 0; // Noted since the start.
};

struct NotedDraw {
	NotedArgs                                 args;
	TableReadAhead::Place                     place;
	uint32_t                                  opcode  = 0;
	uint64_t                                  window  = 0; // BufferCache::DrawWindow() of its packet.
	uint64_t                                  stores  = 0; // Noted before it since the start.
	NotedFlushes                              flushes;     // Before its packet, but behind the last noted store.
	// Registers of the draw. Draws share a context while it does not change, see DrawRuns::Add. A dispatch has
	// only the compute part of the shaders: the rest is of whatever had the slot before, and the context null.
	HW::Context*                              context = nullptr;
	uint64_t                                  context_number = 0; // Draws with the same share a context. Never 0.
	HW::UserConfig                            user_config;
	HW::Shader                                shaders;
	HW::Context                               own_context; // Of any draw in the run, see DrawRuns::Add.
	// What other threads found. The state is only filled if it is ready.
	bool                                      ready = false;
	PerfDiag::RunMiss                         miss  = PerfDiag::RunMiss::Own; // Why it is not ready.
	DrawRenderState                           state;
	ShaderComputeInputInfo                    compute; // Of a dispatch, instead of the state.
	PipelineCache::DrawTables                 tables;
	// Where the buffers of a ready state lie, which points to these.
	std::vector<ShaderBufferRange>            vertex_stage_buffers;
	std::vector<ShaderBufferRange>            pixel_stage_buffers;
	VertexRanges                              vertex_buffers;
	PreparedVertexBuffers                     finished_vertices;
	// What RenderExecutor::LookUpAhead found; the stages point to them. That of a dispatch is the first.
	PreparedBindings                          vertex_bindings;
	PreparedBindings                          pixel_bindings;
	// With gpuBackend.parallelDraws: what a draw thread can say of the draw, its recipe, and the window for copies of
	// guest memory. That has another number after a drop, as the packets read again can then come with other bytes.
	DrawLook                                  look;
	AheadRecipe                               ahead;
	uint64_t                                  copies = 0;
};

// Draws that follow each other with nothing but register packets and flushes between them. The GPU thread notes
// them while it reads the packets, and other threads find their shaders and tables meanwhile. At the
// first other packet the GPU thread records them in their order. A draw that no other thread has
// begun, or that would change something shared, it does as if there were no run.
// Dispatches make runs of their own: a draw would not notice what a dispatch noted before it writes
// to its vertex tables.
class DrawRuns {
public:
	static constexpr uint32_t MaxDraws = 128;
	// So many are recorded once a run of draws is full. The others stay, so that the threads keep their lead.
	static constexpr uint32_t DrawsPerPart = 32;
	// That the guest or the draws of a run may still have to see.
	static constexpr uint32_t MaxStores = 32, MaxStoresBeforeWaits = 16; // The latter while runs end at waits.
	// Whether labels and short stores wait in a run instead of ending it. Not constant for the tests.
	static inline bool s_notes_stores = true;
	// Whether a list of registers behind a flush is read early instead of ending a run of dispatches.
	static inline bool s_reads_early = true;
	// Tests: one in so many of the places to go back to does not hold at its turn. 0 for none.
	static inline uint32_t s_breaks_points = 0;

	DrawRuns(RenderContext& context, uint32_t threads);
	~DrawRuns();
	KYTY_CLASS_NO_COPY(DrawRuns);

	// GPU thread, as everything below.
	[[nodiscard]] bool Empty() const noexcept { return m_added == m_recorded; }
	[[nodiscard]] bool Full() const noexcept { return Pending() == MaxDraws; }
	// Noted and not recorded yet, with the one that Next returned.
	[[nodiscard]] uint32_t Pending() const noexcept { return static_cast<uint32_t>(m_added - m_recorded); }
	// Notes a draw with the registers it has now. context_changed: since the last draw added; dispatches
	// do not look at it.
	void               Add(const NotedArgs& args, const TableReadAhead::Place& place, uint32_t opcode,
	                       const DrawRegisters& registers, bool context_changed);
	// Notes a packet that does nothing but order the draws before it. Only while the run is not empty.
	void               NoteFlush(bool compute);
	// Notes a store behind the draws so far, or returns false if there are too many. Only while the run is not
	// empty. It ends the draw window as a flush does.
	[[nodiscard]] bool NoteStore(const uint32_t* packet, const GuestRange& range, bool point = false);
	// The next noted store, if all draws before it are recorded; else null. It is made between this and StoreDone.
	[[nodiscard]] const NotedStore* NextStore() const noexcept {
		return m_stores_done != m_stores.size() && m_stores[m_stores_done].before <= m_recorded
		           ? &m_stores[m_stores_done] : nullptr;
	}
	void               StoreDone() noexcept {
		auto& store = m_stores[m_stores_done++];
		store.until = m_added;
		m_open_points -= store.point ? 1u : 0u;
		m_open_lists -= store.point && store.packet == nullptr ? 1u : 0u;
	}
	// After that, once its packet has run too.
	void               StoreMade() noexcept { m_stores_made.fetch_add(1, std::memory_order_release); }
	// Notes that a list is read early at this place, for the caller to fill in the rest. Only in a run of dispatches.
	[[nodiscard]] EarlyList& AddEarlyList();
	[[nodiscard]] bool       HasEarlyLists() const noexcept { return m_early_checked != m_early.size(); }
	[[nodiscard]] bool       TakesEarlyLists() const noexcept { return m_early.size() < 2u * MaxDraws || !HasEarlyLists(); }
	// The next list to look at again, if all before it is recorded and stored; else null. It comes before NextStore.
	[[nodiscard]] const EarlyList* NextEarlyList() const noexcept {
		return HasEarlyLists() && m_early[m_early_checked].before <= m_recorded &&
		               m_early[m_early_checked].stores <= m_stores_made.load(std::memory_order_relaxed)
		           ? &m_early[m_early_checked] : nullptr;
	}
	void               EarlyListHolds() noexcept { m_early_checked++; }
	// It does not hold: drops all that was noted since it was read. The run is empty then.
	void               DropFromEarlyList();
	// The same for the point of NextStore, whose flushes are done.
	void               DropFromPoint();
	// Whether a noted store that is not made yet goes to these bytes.
	[[nodiscard]] bool StoresTo(const GuestRange& range) const noexcept;
	// The last store to any of these bytes that is noted but not made; else null.
	[[nodiscard]] const NotedStore* LastStoreTo(const GuestRange& range) const noexcept;
	// Draws noted behind the oldest store that is not made yet.
	[[nodiscard]] uint32_t BehindStore() const noexcept {
		return m_stores_done != m_stores.size() ? static_cast<uint32_t>(m_added - m_stores[m_stores_done].before) : 0u;
	}
	// Whether a thread may have read the draw's vertex tables before a store to them was made. The draw is that
	// of Next, with all stores before it made. Its other tables are looked at again anyway, see TableReadAhead.
	[[nodiscard]] bool HasOldVertexTables(const NotedDraw& draw) const noexcept;
	// Whether a ready draw's vertex tables lie in these bytes, in whole or in part.
	[[nodiscard]] static bool ReadsVertexTables(const NotedDraw& draw, const GuestRange& range) noexcept;
	// Those after the last draw that is not recorded yet. To be asked for once all are recorded.
	[[nodiscard]] NotedFlushes TakeFlushes() noexcept { return std::exchange(m_flushes, {}); }
	// GPU thread: it has ended the window of so many.
	void               FlushesDone(uint32_t count) noexcept { m_open_flushes -= count; }
	// Whether a flush or a wait lies behind a draw that is not recorded yet.
	[[nodiscard]] bool HasOpenFlushes() const noexcept { return (m_open_flushes | m_open_points) != 0; }
	// Whether nothing was noted since the last point but draws. Only while one is open.
	[[nodiscard]] bool IsBehindPoint() const noexcept { return m_flushes.count == 0 && m_point_is_last; }
	[[nodiscard]] bool HasOpenPoints() const noexcept { return m_open_points != 0; }
	// The draw window of the packet at hand, once the draws noted before it are recorded.
	[[nodiscard]] uint64_t Window() const;
	// Whether the run is one of dispatches. Only while it is not empty.
	[[nodiscard]] bool HoldsDispatches() const noexcept { return m_dispatches; }
	// All noted in this run so far, also those that are recorded, and whether they are too few to wake a thread.
	[[nodiscard]] uint32_t Length() const noexcept { return static_cast<uint32_t>(m_added - m_first); }
	[[nodiscard]] bool     IsShort() const noexcept { return Length() < m_worth_waking; }
	// The next draw to record. It stays valid until Done.
	[[nodiscard]] NotedDraw& Next();
	void                Done() noexcept {
		if (m_stream != nullptr) [[unlikely]] ReleaseStream(At(m_recorded).draw);
		m_recorded++;
		m_waking = false;
	}
	// The draw after that of Next, if another thread is through with it; else null.
	[[nodiscard]] const NotedDraw* Following() const noexcept {
		if (m_added - m_recorded < 2u) return nullptr;
		const auto& slot = At(m_recorded + 1u);
		return slot.progress.load(std::memory_order_acquire) == Progress::Done && slot.draw.ready ? &slot.draw
		                                                                                        : nullptr;
	}
	// The draw before that of Next, if it was of this run and no other one has its slot yet; else null.
	[[nodiscard]] const NotedDraw* Before() const noexcept {
		return m_recorded != m_first && !Full() ? &At(m_recorded - 1u).draw : nullptr;
	}
	// For the statistics: counts what two draws that follow each other have in common, if threads prepared both.
	static void         CountSame(const NotedDraw& draw, const NotedDraw& before);
	// Hands what the threads counted to the read-ahead. Only while the run is empty.
	void                CollectCounts();
	// What the threads did since the last call. Only timed with ImageStamps::s_on. Time asleep counts once it ends.
	[[nodiscard]] DrawCount::ThreadTimes TakeTimes() noexcept {
		DrawCount::ThreadTimes times {m_working.exchange(0, std::memory_order_relaxed),
		                              m_awake.exchange(0, std::memory_order_relaxed),
		                              m_asleep.exchange(0, std::memory_order_relaxed), m_threads.size()};
		if (m_stream != nullptr) {
			times.bytes      = m_stream->TakeBytes();
			times.blocks     = m_stream->BlocksInUse();
			times.all_blocks = m_stream->BlockCount();
		}
		return times;
	}
	// Where the recipes' copies are. Null without gpuBackend.parallelDraws.
	[[nodiscard]] const DrawStream* Stream() const noexcept { return m_stream.get(); }

private:
	friend struct DrawRunsTestAccess;

	enum class Progress : uint32_t { Waiting, Done };
	struct alignas(64) Slot {
		std::atomic<Progress> progress {Progress::Waiting};
		NotedDraw             draw;
	};

	// writer: of this thread, or null.
	void               Work(const std::stop_token& stop, PipelineCache::Finder& finder, DrawStream::Writer* writer);
	// Whether the draw reads by address.
	[[nodiscard]] bool Prepare(uint64_t number, PipelineCache::Finder& finder, DrawStream::Writer* writer) const;
	void               Describe(NotedDraw& draw) const;
	void               LookUp(ShaderStageRuntime& stage, uint64_t window, PreparedBindings& bindings, bool finishes) const;
	void               ReleaseStream(NotedDraw& draw) const noexcept;
	// Closes the pages the guest wrote, for the first call of each draw window. It takes locks that the
	// GPU thread and the guest's faults spin for, so the caller holds none.
	void               CloseForReaders(uint64_t window);
	[[nodiscard]] Slot& At(uint64_t draw) const { return m_slots[draw % MaxDraws]; }
	// Drops all that is not recorded. These flushes are noted then.
	void                Drop(const NotedFlushes& flushes);

	RenderContext&                                      m_context;
	std::unique_ptr<Slot[]>                             m_slots;
	std::vector<std::unique_ptr<PipelineCache::Finder>> m_finders; // One per thread.
	// With gpuBackend.parallelDraws. The writers, one per thread, go first.
	std::unique_ptr<DrawStream>                         m_stream;
	std::vector<std::unique_ptr<DrawStream::Writer>>    m_writers;
	uint64_t                                            m_drops = 0; // See NotedDraw::copies.
	// Tests, for the check mode: 1 the draw call of recipes is wrong, 2 a word to push.
	uint32_t                                            m_plants_recipe = 0;
	// Draws are counted from the start. Those before m_claimed belong to one thread each.
	uint64_t                                            m_added    = 0;
	uint64_t                                            m_recorded = 0;
	uint64_t                                            m_first    = 0; // Of this run.
	uint64_t                                            m_contexts = 0; // Copied since the start.
	NotedFlushes                                        m_flushes; // Since the last draw added.
	uint32_t                                            m_open_flushes = 0; // Of the whole run.
	uint32_t                                            m_open_points  = 0; // Noted and not done.
	uint32_t                                            m_open_lists   = 0; // Those of them without a wait.
	bool                                                m_point_is_last = false; // No flush or store came after it.
	bool                                                m_past_wait     = false; // The run went on past one.
	std::vector<NotedStore>                             m_stores; // Of this run. Those made come first.
	size_t                                              m_stores_done = 0;
	uint64_t                                            m_stores_noted = 0; // Since the start.
	std::atomic<uint64_t>                               m_stores_made {0};
	std::vector<EarlyList>                              m_early; // Those that hold come first.
	size_t                                              m_early_checked = 0;
	bool                                                m_waking   = false; // Since the last draw was recorded.
	bool                                                m_dispatches = false;
	// Whether the threads also work out where buffers lie. Temporary: not with KYTY_DRAW_RANGES=0.
	bool                                                m_describes = true;
	bool                                                m_plants_difference = false; // Tests, for the check mode.
	// How long a thread without work looks for some before it sleeps.
	std::chrono::microseconds                           m_spin_time;
	uint64_t                                            m_batch_size   = 2;
	uint64_t                                            m_worth_waking = 4;
	int                                                 m_priority     = 1;
	alignas(64) std::atomic<uint64_t> m_published {0};
	alignas(64) std::atomic<uint64_t> m_claimed {0};
	alignas(64) std::atomic<uint32_t> m_wake {0};
	std::atomic<uint32_t>             m_sleeping {0};
	std::atomic<uint64_t>             m_closed_before {0}; // Windows from here on have to be closed for.
	alignas(64) std::atomic<uint64_t> m_at {0}; // The draw the GPU thread is at.
	alignas(64) std::atomic<uint64_t> m_working {0}, m_awake {0}, m_asleep {0}; // See TakeTimes.
	alignas(64) std::vector<std::jthread> m_threads;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWRUNS_H_
