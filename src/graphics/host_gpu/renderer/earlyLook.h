#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYLOOK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYLOOK_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/earlyNotes.h"
#include "graphics/host_gpu/renderer/earlyTextures.h"
#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

// Looks at draws and dispatches while the game still records their list (KYTY_EARLY_LOOK), on the draw threads and only
// while those have nothing submitted to do. It follows the packets of each list from its start, so it knows the
// registers that the list sets itself, and reads the tables of the shaders. All it finds is a guess: the game may
// change every word until the submission, throw the list away or send it twice. So nothing is used that is not compared
// once the list is submitted, and again at the turn of the draw as all that is read ahead. It never waits,
// never faults and never changes what the GPU thread owns.
class EarlyLook {
public:
	using Seen = TableReadAhead::Seen;

	// Of one draw thread.
	struct Worker {
		std::shared_ptr<TableReadAhead::Scratch> scratch;
		TableReadAhead::EarlyItem                item;
		std::vector<uint32_t>                    words;
		std::vector<EarlyNotes::Note>            notes; // Those at hand, all of one list.
	};

	// context: for textures, or null.
	explicit EarlyLook(TableReadAhead& read_ahead, RenderContext* context = nullptr);
	~EarlyLook();
	KYTY_CLASS_NO_COPY(EarlyLook);

	[[nodiscard]] Worker NewWorker() const { return {.scratch = m_read_ahead.NewScratch()}; }

	// Any thread: whether enough is noted to stay awake for.
	[[nodiscard]] bool HasWork() const noexcept;
	// A draw thread: looks at some draws of one list, until stop says that there is submitted work. Returns false if
	// there was nothing to do.
	template <typename Stop>
	bool DoSome(Worker& worker, Stop&& stop) {
		if (!HasWork()) [[likely]] {
			return false;
		}
		auto* const list = Begin(worker);
		if (list == nullptr) {
			return false;
		}
		size_t done = 0;
		while (done < worker.notes.size() && !stop()) Look(*list, worker.notes[done++], worker);
		End(*list, worker, done);
		return true;
	}

	// With KYTY_EARLY_LOOK=2. GPU thread: it comes to this packet, the number-th draw or dispatch of its list.
	void OnTurn(const uint32_t* packet, bool draw, uint32_t number, uint64_t serial, uint64_t submitted);
	// With KYTY_EARLY_LOOK=3, between two frames.
	static void NextFrame(int64_t seconds);
	// A draw thread: the tables of a stage are read.
	void OnStage(const ShaderRecompiler::IR::ResourcePlan& plan, const ShaderRecompiler::IR::ResourceSnapshot& resources,
	             std::span<const TableReadAhead::ExpectedHeap> heaps) {
		if (m_textures != nullptr) m_textures->OnStage(plan, resources, heaps);
	}
	// Null without a context.
	[[nodiscard]] EarlyTextures* Textures() const noexcept { return m_textures.get(); }
	// GPU thread, for the performance log. Begins the sums anew.
	void Print(std::FILE* out, double frames);

	[[nodiscard]] static uint64_t HashWords(std::span<const uint32_t> words, uint64_t seed) noexcept {
		auto hash = seed ^ (words.size() * 0x9e3779b97f4a7c15ull);
		for (const auto word: words) {
			hash = (hash ^ word) * 0xff51afd7ed558ccdull;
			hash ^= hash >> 32u;
		}
		return hash;
	}

private:
	friend struct EarlyLookTestAccess;

	using StageRead = TableReadAhead::StageRead;

	// The draws of a list from this number on count by themselves: the card waits for those before it.
	static constexpr uint32_t FirstOfList = 200;
	static constexpr size_t   Groups      = 4; // First draws, other draws, first dispatches, other dispatches.
	[[nodiscard]] static size_t Group(bool draw, uint32_t number) noexcept {
		return (draw ? 0u : 2u) + (number > FirstOfList ? 1u : 0u);
	}

	struct List {
		std::shared_ptr<TableReadAhead::EarlyList> early;
		std::deque<EarlyNotes::Note>               notes;
		const uint32_t* bottom = nullptr; // Of the last draw looked at.
		const uint32_t* end    = nullptr;
		uint64_t        last   = 0; // Ticks of the newest note.
		bool            busy   = false; // A thread has it, and bottom, end and early are that one's.
		bool            queued = false; // In m_ready.
		bool            all    = false; // No more is to come before the submission.
	};
	// A draw or dispatch that was looked at, for the check. Or one that came to its turn before anybody looked.
	struct Record {
		const uint32_t*                    begin = nullptr;
		uint32_t                           size_dw = 0;
		bool                               draw    = false;
		bool                               missed  = false; // Of the second kind.
		uint32_t                           turns   = 0;
		uint64_t                           hash = 0, lists_hash = 0;
		uint64_t                           ticks  = 0; // Of the look, or of the turn for the second kind.
		uint64_t                           serial = 0; // Of the list of its last turn.
		std::vector<TableReadAhead::Range> lists;
	};
	struct Turns {
		uint64_t all = 0, looked = 0, packets = 0, lists = 0, both = 0;
		uint64_t ahead = 0;       // Looked at 1 ms or more before the submission.
		int64_t  before_submission = 0, before_turn = 0; // Ticks.
	};

	List* Begin(Worker& worker);
	void  Look(List& list, const EarlyNotes::Note& note, Worker& worker);
	void  End(List& list, Worker& worker, size_t done);
	void  Collect();            // Under m_mutex: from the rings to the lists.
	void  Queue(List& list);    // Under m_mutex: if it has notes that are ready and no thread.
	void  AddRecord(const EarlyNotes::Note& note, const uint32_t* begin, const Worker& worker);
	[[nodiscard]] double TicksPerMs() const;

	TableReadAhead&                m_read_ahead;
	std::unique_ptr<EarlyTextures> m_textures;

	std::mutex                                             m_mutex;
	std::unordered_map<const void*, std::unique_ptr<List>> m_lists; // By the game's object.
	std::deque<List*>                                      m_ready;
	std::atomic<uint32_t>                                  m_ready_count {0};
	std::atomic<uint32_t>                                  m_seen_done {0}; // Of EarlyNotes::g_all_done.
	std::vector<EarlyNotes::Note>                          m_collected; // Scratch.

	// Any thread adds.
	std::array<std::atomic<uint64_t>, 2>                                         m_looked {}; // Draws, dispatches.
	std::atomic<uint64_t>                                                        m_begun {0}, m_not_followed {0}, m_not_read {0};
	std::array<std::atomic<uint64_t>, static_cast<size_t>(StageRead::Kinds)>     m_read {};
	std::atomic<uint64_t>                                                        m_no_pixel_program {0}; // Of those without.

	// For the check only.
	std::mutex                                 m_records_mutex;
	std::unordered_map<const uint32_t*, Record> m_records; // By the packet.
	std::array<Turns, Groups>                  m_turns {};
	uint64_t                                   m_never = 0, m_twice = 0, m_late = 0, m_not_noted = 0;
	std::vector<uint32_t>                      m_turn_words; // GPU thread.

	const uint64_t                              m_first_ticks = Common::LongFrames::Detail::Ticks();
	const std::chrono::steady_clock::time_point m_first_time  = std::chrono::steady_clock::now();
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EARLYLOOK_H_
