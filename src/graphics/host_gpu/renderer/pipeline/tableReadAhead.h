#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEREADAHEAD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEREADAHEAD_H_

#include "common/common.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

class EarlyLook;

// KYTY_CARD_WORDS=1: where a stage was read ahead and a word of it left to the card, but the card has not written that
// word by its turn, the GPU thread reads the word and keeps the rest. 0 (default): it throws the result away and reads
// the stage again. 2: as 1, and it reads each such stage again and compares. Not constant for the tests.
inline int g_card_words = [] {
	const char* value = std::getenv("KYTY_CARD_WORDS");
	return value == nullptr ? 0 : std::atoi(value);
}();

// Materializes the resources of draws and dispatches on helper threads, ahead of the GPU thread.
// A helper goes through a list as soon as the guest submits it. Queue 0 and the other queues have
// one each, as the GPU thread puts compute lists between the parts of a long graphics list that its
// helper is still reading. What a helper finds is a guess: the
// GPU thread takes it only if the shader, its inputs and every word read are still the same, and
// else does the work as without the helper. The helper never makes the GPU thread wait, reads
// guest memory only through its backing, and gives a stage up when anything about it is unusual.
class TableReadAhead {
public:
	using ResourcePlan   = ShaderRecompiler::IR::ResourcePlan;
	using Snapshot       = ShaderRecompiler::IR::ResourceSnapshot;
	using Specialization = ShaderRecompiler::IR::ResourceSpecialization;
	using SrtRuntime     = ShaderRecompiler::IR::SrtRuntime;
	using Words          = LibKernel::Memory::TableWords;

	struct Memory {
		// Any thread: copies guest bytes, or returns false. Never faults or waits.
		bool (*read)(uint64_t address, void* data, uint64_t size);
		// Any thread: the same for packets and register lists the first one cannot read.
		bool (*read_host)(uint64_t address, void* data, uint64_t size) = LibKernel::Memory::TryReadHost;
		// GPU thread: what the GPU thread would read there now, compared with these words.
		Words (*compare)(uint64_t address, std::span<const uint32_t> words);
		// Any thread: words read from a page after its stamp need no comparison while it holds and
		// no mapping changed. There is no stamp, but 0, while a change could go unnoticed.
		uint32_t (*stamp)(uint64_t address)             = LibKernel::Memory::WatchedPageStamp;
		bool (*holds)(uint64_t address, uint32_t stamp) = LibKernel::Memory::HasPageStamp;
		uint32_t (*mappings)()                          = LibKernel::Memory::MappingEpoch;
		// GPU thread: whether the changes of mappings since then leave the range alone.
		bool (*keeps_mapping)(uint32_t since, uint64_t address, uint64_t size) = LibKernel::Memory::KeepsMapping;
		// Helper, before it reads a list: closes the pages the guest wrote for it, so their stamps
		// hold and the GPU thread finds them closed.
		void (*close_written)()                         = LibKernel::Memory::CloseWrittenPages;
	};

	struct Counts {
		// GPU thread, by stage.
		uint64_t used = 0, overtaken = 0, unread = 0, other_program = 0, other_inputs = 0,
		         changed = 0, gpu_written = 0, other_heap = 0, wrong = 0;
		uint64_t used_heaps = 0; // Of the used ones.
		uint64_t used_close = 0; // Of the used ones, those of read_close.
		uint64_t read_here  = 0; // Stages read by ReadHere.
		uint64_t assumed_words = 0, assumed_wrongly = 0; // Checked on the GPU thread, and stages given up for one.
		uint64_t settled_words = 0, settled = 0; // Read here in place of that, and the stages kept so.
		uint64_t words = 0, words_held = 0, compare_ns = 0; // Compared, and not because of a stamp.
		uint64_t buffers = 0, buffers_beside_gpu = 0, buffers_gpu_written = 0; // Check mode only.
		// Helper, by stage: read, and why not.
		uint64_t read = 0, passed = 0, no_program = 0, no_registers = 0, skipped = 0, gave_up = 0,
		         failed_checks = 0, no_room = 0;
		uint64_t read_close = 0; // Of read, those just in front of the GPU thread that only the helper can read.
		uint64_t lists = 0, cut_lists = 0, resumed = 0, busy_ns = 0;
		// Of the above, those of lists of other queues than 0.
		uint64_t compute_overtaken = 0, compute_unread = 0, compute_lists = 0, compute_cut_lists = 0,
		         compute_busy_ns = 0;
		std::array<uint64_t, 7> cuts {}; // By Cut.
	};

	// Why the GPU thread had to do a stage itself.
	enum class Why : uint8_t {
		Unknown,    // Nothing was noted, as for a list left early or registers not known.
		Passed,     // Too close to the GPU thread when the helper came to it.
		Skipped,    // The shader has too many misses.
		GaveUp,     // The helper could not read it.
		NoRoom,
		NoProgram,  // The shader is not known yet.
		Lost,       // Another thread took the result, and the draw could not use it.
		Overtaken,  // The helper had not come to it.
		OtherProgram, OtherInputs, Changed, GpuWritten, OtherHeap,
		Reasons,
	};
	// The stages of one shader that the GPU thread did itself.
	struct Unserved {
		uint64_t   base = 0, hash = 0;
		ShaderType stage           = ShaderType::Unknown;
		bool       uses_image_heap = false;
		uint32_t   misses = 0, own_misses = 0; // Of the helper's results and the other threads', as of now.
		uint64_t   total  = 0;
		std::array<uint64_t, static_cast<size_t>(Why::Reasons)> by {}; // By Why.
	};

	// What became of a stage of a draw or dispatch whose list is not submitted yet.
	enum class StageRead : uint8_t {
		None, // It has no such stage.
		Made, // Its tables are read.
		NoRegisters, NoProgram, GaveUp, NoRoom,
		Kinds
	};

	// What came of a stage's early result once its list was submitted. Held against the registers and words of then.
	enum class Seen : uint8_t {
		Same,        // As it was: the helper takes it over in place of reading the stage.
		CardPage,    // The same as far as the helper can tell: some words lie on pages that the card wrote to.
		Changed,     // A table word.
		OtherInputs, // Another shader or other registers.
		Nothing,     // There is none.
		Instead,     // Another thread took it, as the helper had passed the stage or not come to it.
		InsteadChanged, // It did not hold there.
		Wrong,       // KYTY_EARLY_LOOK=2: reading again came to another outcome from the same words.
		Kinds
	};

	static constexpr uint32_t QueueCount = 57;
	static constexpr uint32_t MaxHelpers = 2;
	// KYTY_READ_AHEAD_HELPERS=1: one helper reads the lists of all queues, as before.
	static uint32_t           HelpersWanted();

	class List;
	struct Reader;
	struct Shader;
	// A list that the game still records: the registers its packets set so far. What is inherited from the list before
	// is not known, and a stage that needs such a register is not read.
	struct EarlyList;
	struct Scratch; // Of one thread.

	// Where a draw or dispatch stands in the lists, which with the stage names its results.
	struct Place {
		List*           list   = nullptr;
		const uint32_t* packet = nullptr;
		uint32_t        number = 0; // Of the packet in the list, from 1 on.
	};
	struct Range {
		uint64_t address = 0;
		uint32_t count   = 0; // Words, within one page if there is a stamp.
		uint32_t stamp   = 0; // Of the page, from before the words were read.
	};
	// What a thread that takes results keeps between them.
	struct Taker {
		Counts              counts;
		uint32_t            taken      = 0;
		const ResourcePlan* known_plan = nullptr; // Of the last result used, whose shader is known.
		uint64_t            known_base = 0;
		std::shared_ptr<Reader> reader; // Scratch of ReadHere, from its first call on.
		uint32_t                skips = 0; // Of ReadHere, for shaders with many misses.
		uint32_t                worker_skips = 0; // Of TakeAhead, for shaders whose helper results fail Holds.
		bool                    worker_skipped = false; // True if TakeAhead just skipped the current stage.
		// Of the helper's result that the last TakeAhead turned down, if it did.
		Shader*                 rejected = nullptr;
	};

	// check: the GPU thread also does the work itself and compares. Other threads that take results
	// hold readers shared meanwhile.
	TableReadAhead(const Memory& memory, bool check, std::shared_mutex* readers = nullptr,
	               uint32_t helpers = HelpersWanted());
	~TableReadAhead();
	KYTY_CLASS_NO_COPY(TableReadAhead);

	// Any thread: hands a list to its queue's helper, in the order of the queue.
	std::shared_ptr<List> Submit(uint32_t queue, std::span<const uint32_t> commands);
	// Ends the helpers, in the middle of a list if need be. Results so far stay usable.
	void Stop();

	// GPU thread. A list may begin several times before it is complete.
	void Begin(List* list) { m_list = list; }
	void End(bool complete);
	// True if the helper left the list and has not read this draw or dispatch: it could not follow the
	// list from here on, or found another way through it than the GPU thread, which decides with
	// the values of now. Resume then lets it go on.
	bool NextPacket(const uint32_t* packet, uint32_t opcode);
	// Hands the helper the list from the packet of the last NextPacket on: what is left of each open
	// buffer, the innermost first, and the shader registers as offset and value.
	void Resume(std::vector<std::span<const uint32_t>>            rest,
	            std::vector<std::pair<uint32_t, uint32_t>> registers, uint64_t dispatch_base);
	[[nodiscard]] Place Here() const;
	// Goes back to a draw of the list whose packet was passed over, and forth again.
	void GoTo(const Place& place);
	// Goes back for good: the packets behind the place are read again.
	void Rewind(const Place& place);
	void NextBuffer(bool beside_gpu_written, bool gpu_written);
	// Fills resources and specialization as MaterializeResources would, or returns false.
	// Acquires the image heaps of the stage from runtime.image_heap, as the materialization does.
	// hash receives HashSpecialization of the specialization, which saves reading it to compare.
	bool Take(const ResourcePlan& plan, const SrtRuntime& runtime, Snapshot& resources,
	          Specialization& specialization, uint64_t* hash = nullptr);
	// A view of a resident image heap, as the GPU thread last got it. Where its slots are is not
	// kept: the guest moves its tables, and Take asks for them anyway.
	struct HeapView {
		HeapView(const ShaderRecompiler::IR::ImageHeapRequest& request);
		// Whether both probe the same places of their tables.
		[[nodiscard]] bool SamePlaces(const HeapView& other) const;

		uint64_t                            base = 0, size = 0, step = 0, first = 0, limit = 0;
		ShaderRecompiler::IR::ImageResource root; // What the heap keeps of the request's.
		std::vector<ShaderRecompiler::IR::DescriptorValue> kinds;
	};
	// An image heap that a stage was read with. Only the GPU thread can acquire it, see AcquireHeaps.
	struct ExpectedHeap {
		ShaderRecompiler::IR::ImageHeapRequest request;
		uint32_t                               image = 0; // request.root in the plan.
		HeapView                               view;      // As expected.
	};
	// What was read for a result that another thread took.
	struct Origin {
		std::vector<Range> held; // On pages with a stamp, which was current when it was taken.
		// Without a stamp that would tell of a change, so the GPU thread compares the words when the
		// result is used. On pages with GPU-written bytes nobody has compared them yet: only the GPU
		// thread knows which bytes those are.
		std::vector<Range>    open;
		std::vector<uint32_t> open_words;
		std::vector<uint64_t> assumed; // Words left to the GPU, which must have written them. See LearnGpuWords.
		std::vector<ExpectedHeap> heaps; // For AcquireHeaps, before the result is used.
		uint32_t              mappings = 0; // As the stamps need it.
		uint64_t              shader_base = 0; // After ReadHere, until NoteUse.
		bool                  settled = false; // Some word that was left to the card was read at the turn.
		Shader*               shader = nullptr; // Whose stage it is, for NoteUse.

		void Clear() {
			held.clear();
			open.clear();
			open_words.clear();
			assumed.clear();
			heaps.clear();
			settled     = false;
			shader_base = 0;
			shader      = nullptr;
		}
	};
	// The same on any thread, but for the image heaps, which AcquireHeaps does. Without a result it could
	// use, it changes nothing, and the GPU thread finds the result as it was.
	bool TakeAhead(const Place& place, Taker& taker, const ResourcePlan& plan,
	               const SrtRuntime& runtime, Snapshot& resources, Specialization& specialization,
	               Origin& read, uint64_t* hash = nullptr);
	// Any thread but the GPU thread and the helper: reads the stage itself, for one that the helper
	// passed or has not come to. The rest is as for TakeAhead. False also for shaders that the
	// helper does not know yet, as only the GPU thread can tell it about them (Learn).
	bool ReadHere(Taker& taker, const ResourcePlan& plan, const SrtRuntime& runtime,
	              Snapshot& resources, Specialization& specialization, Origin& read,
	              uint64_t* hash = nullptr);
	// GPU thread: how the words without a stamp compare now. Those that the card wrote only this thread can tell.
	[[nodiscard]] Words CheckOpen(const Origin& read) const;
	// GPU thread: false if what was read has changed since.
	[[nodiscard]] bool Holds(const Origin& read) { return HoldsBesideCard(read) && GpuWrote(read.assumed, m_taker.counts); }
	// The same at the turn of the stage, whose resources may get words that the card was to write, see g_card_words.
	[[nodiscard]] bool Holds(Origin& read, Snapshot& resources);
	// GPU thread, for the draw at hand: acquires the image heaps of a stage that another thread took or read,
	// and stores where their slots are. specialization is the one it got. False if a heap has other kinds
	// than expected. May be called again for the same draw.
	[[nodiscard]] bool AcquireHeaps(const Origin& read, const ResourcePlan& plan,
	                                ShaderRecompiler::IR::ImageHeapSource* heaps, Snapshot& resources,
	                                const Specialization& specialization);
	// The same for a draw that may go the short way, with heaps that only answer. Counts nothing and learns nothing.
	[[nodiscard]] static bool AskHeaps(const Origin& read, const ResourcePlan& plan,
	                                   ShaderRecompiler::IR::ImageHeapSource& heaps, Snapshot& resources,
	                                   const Specialization& specialization) {
		return AcquireHeaps(std::span {read.heaps}, plan, &heaps, resources, specialization);
	}
	// GPU thread: whether the result could be used. Other threads read shaders whose results mostly
	// cannot only now and then.
	void NoteUse(Origin& read, bool used);
	// The source to put between a materialization and the resident heaps, so that the helper learns
	// what they are.
	ShaderRecompiler::IR::ImageHeapSource* Observe(ShaderRecompiler::IR::ImageHeapSource* heaps) {
		m_observer.source = heaps;
		return heaps != nullptr ? &m_observer : nullptr;
	}
	// Tells the helper which plan the shader at runtime.shader_base has. The plan must outlive it.
	void Learn(const ResourcePlan& plan, const SrtRuntime& runtime);
	// GPU thread, after it materialized a stage itself and read back what the host needs. Only this thread knows which bytes the GPU wrote,
	// and it leaves such words to the GPU. The others now do so for the same flattened words of the shader,
	// and a result holds only if this thread finds each of them GPU-written at its turn: then it would
	// have left out just these, and every other word is compared or stamped as always.
	// The words change only once eight more stages found other ones than results were used, so that a
	// few draws with another kind of table do not cost all others their results.
	void LearnGpuWords(const ResourcePlan& plan, const SrtRuntime& runtime, const Snapshot& resources);

	// A draw or dispatch of a list that is not submitted yet.
	struct EarlyItem {
		bool                     followed = false; // Else its packets made no sense, and the registers are forgotten.
		std::array<StageRead, 2> stages {};
		std::vector<Range>       lists; // The register lists that its packets name, without stamps.
		uint64_t                 lists_hash = 0;
	};
	[[nodiscard]] static std::shared_ptr<EarlyList> NewEarlyList();
	[[nodiscard]] std::shared_ptr<Scratch>          NewScratch() const;
	// The game records another list, or began anew. Results of the old one may be replaced.
	static void RestartEarly(EarlyList& early);
	// Any thread, for a list one at a time: sets the registers of these packets, a copy of those at guest up to and with
	// a draw or dispatch, and reads the tables of its stages. What it finds waits for the packet's turn.
	void ReadEarly(EarlyList& early, Scratch& scratch, const uint32_t* guest, std::span<const uint32_t> words,
	               EarlyItem& item);
	// Any thread: how many since the log last took them.
	[[nodiscard]] std::atomic<uint64_t>& EarlyCount(bool draw, Seen seen) noexcept {
		return m_early_counts[draw ? 0u : 1u][static_cast<size_t>(seen)];
	}
	// Told of each draw and dispatch at its turn with KYTY_EARLY_LOOK=2. Only while the GPU thread does nothing.
	void SetEarlyLook(EarlyLook* look) { m_early_look = look; }
	// Any thread: copies packets or words, or returns false.
	[[nodiscard]] bool ReadPackets(uint64_t address, void* data, uint64_t size) const;

	[[nodiscard]] bool Checks() const { return m_check; }
	// GPU thread: the counts since the last call.
	Counts TakeCounts();
	// GPU thread: the shaders of the stages it did itself since the last call, those with most first.
	std::vector<Unserved> TakeUnserved();
	// GPU thread, while no other thread takes results: adds the counts of one that did.
	void   AddCounts(Taker& taker);
	void   DumpDiagStats(FILE* out, double seconds);

private:
	// GPU thread: whether the GPU wrote all these words and nobody read them back.
	[[nodiscard]] bool GpuWrote(std::span<const uint64_t> assumed, Counts& counts) const;
	// The same, but for the words left to the card.
	[[nodiscard]] bool HoldsBesideCard(const Origin& read) const;
	// GPU thread: whether all these words are as the result needs them. Those that the card has not written go from
	// assumed and from the words to copy into the flattened ones. They are added to ranges and words, to be compared as
	// any other from here on. settled: set if there was one.
	[[nodiscard]] bool SettleCardWords(std::vector<uint64_t>& assumed, Snapshot& resources, std::vector<Range>& ranges,
	                                   std::vector<uint32_t>& words, bool& settled);
	struct Observer final: ShaderRecompiler::IR::ImageHeapSource {
		explicit Observer(TableReadAhead& read_ahead): owner(read_ahead) {}
		bool Acquire(const ShaderRecompiler::IR::ImageHeapRequest& request,
		             ShaderRecompiler::IR::ImageHeapView&          view) override;

		TableReadAhead&                        owner;
		ShaderRecompiler::IR::ImageHeapSource* source = nullptr;
	};
	struct Inputs;
	struct Result;
	struct Registers;
	struct Log;
	struct Reading;
	struct Helper;
	// Lists, CutLists and BusyNs are those of queue 0 only.
	enum HelperCount { Read, Passed, NoProgram, NoRegisters, Skipped, GaveUp, FailedChecks, NoRoom,
	                   ReadClose, Lists, CutLists, Resumed, BusyNs, ComputeLists, ComputeCutLists, ComputeBusyNs,
	                   HelperCounts };
	// Where a stage is that the helper comes to in a list the GPU thread is working on.
	enum class Near {
		No,
		Lead, // Left to the other threads, unless it is of an indirect dispatch.
		Gone, // The GPU thread would come first.
	};
	// Why the helper left a list before its end.
	enum class Cut { Done, Limit, Unmapped, Packet, RegisterList, Branch, Failed };

	static constexpr uint32_t ShaderSlots = 1u << 14u, ShaderProbes = 32;
	// A frame has up to about 12,000 stages, and the helper may be most of one ahead.
	static constexpr uint32_t ResultSlots = 1u << 15u, ResultProbes = 16;

	void    Run(Helper& helper, const std::stop_token& stop);
	Helper& HelperOf(uint32_t queue) const;
	bool    ReadList(List& list, Registers& registers, const std::stop_token& stop);
	enum class Did : uint8_t { Nothing, Set, NoList };
	Did     SetRegisters(Registers& registers, uint32_t queue, const uint32_t* packet, uint32_t length,
	                     std::vector<uint32_t>& pairs) const;
	std::array<StageRead, 2> ReadItem(List& list, const Registers& registers, Scratch& scratch, const uint32_t* packet,
	                                  const uint32_t* guest, uint32_t length, Near near_gpu);
	// Helper: gives a submitted stage the result of an early look if that still holds. It is gone else.
	bool    TakeOver(List& list, Scratch& scratch, const uint32_t* packet, uint64_t key, const Inputs& wanted, bool close);
	Seen    Renew(Result& result);
	const HeapView* LikeliestView(const HeapView& view) const;
	// seen, or what else it is. reader is made if need be.
	Seen    CheckHanded(const Result& early, std::shared_ptr<Reader>& reader, Seen seen);
	static bool IsGood(Seen seen) noexcept { return seen == Seen::Same || seen == Seen::CardPage; }
	// Counts the reason and returns false.
	bool    Leave(Cut reason, uint64_t address = 0, uint32_t header = 0);
	// Acquires the heaps only for the GPU thread; without, they are left to it in read.
	template <bool GpuThread>
	bool    TakeResult(const Place& place, Taker& taker, const ResourcePlan& plan,
	                   const SrtRuntime& runtime, Snapshot& resources, Specialization& specialization,
	                   Origin* read, uint64_t* hash);
	bool    ReadBuffer(List& list, Registers& registers, uint64_t address, uint32_t count,
	                   uint32_t depth, const std::stop_token& stop);
	StageRead ReadStage(List& list, const Registers& registers, Scratch& scratch, const uint32_t* packet,
	                    uint32_t address_register, uint32_t rsrc2_register, uint32_t user_data_register,
	                    const SrtRuntime& dispatch, Near near_gpu);
	bool    Materialize(Log& log, Result& result, const SrtRuntime& dispatch);
	static bool AcquireHeaps(std::span<const ExpectedHeap> expected, const ResourcePlan& plan,
	                         ShaderRecompiler::IR::ImageHeapSource* heaps, Snapshot& resources,
	                         const Specialization& specialization);
	Shader* FindShader(uint64_t base, bool insert);
	void    PrefetchAfter(uint32_t slot) const;
	// Any thread: leaves word of why a stage has no result, for the GPU thread to count if it looks.
	void    Note(uint64_t key, Why why);
	// GPU thread.
	void    CountUnserved(const ResourcePlan& plan, uint64_t shader_base, Why why);
	// The slot with this key, which is the caller's until it stores a key again; ResultSlots when there is none.
	uint32_t Find(uint64_t key);
	// Takes over the free or finished slot for a new result; ResultSlots when there is none.
	uint32_t Claim(uint64_t key, bool early);
	void    Count(HelperCount what, uint64_t amount = 1) {
		m_helper_counts[what].fetch_add(amount, std::memory_order_relaxed);
	}

	const Memory m_memory;
	const bool   m_check;

	std::unique_ptr<Shader[]> m_shaders; // By base address; the GPU thread adds.
	// Results by packet and stage; the helpers fill them, the GPU thread takes them. A key of 0 marks
	// a free slot. The keys lie apart so that a search touches few cache lines.
	std::unique_ptr<std::atomic<uint64_t>[]> m_keys;
	std::unique_ptr<Result[]>                m_results;
	// Where the helper put the result after this one; a hint for the prefetch only.
	std::unique_ptr<std::atomic<uint32_t>[]> m_next;
	// Keys of stages without a result, with a Why in the low bits. Later ones replace earlier ones.
	std::unique_ptr<std::atomic<uint64_t>[]> m_notes;
	std::unordered_map<uint64_t, Unserved>   m_unserved; // GPU thread, by base address.

	// Written by the GPU thread, under the lock and only if it is free; read by the helpers.
	std::mutex            m_heap_mutex;
	std::vector<HeapView> m_heaps; // The one learned last at the end.
	Observer              m_observer {*this};

	List*          m_list = nullptr;
	EarlyLook*     m_early_look = nullptr;
	Taker          m_taker;
	Snapshot       m_check_resources;
	Specialization m_check_specialization;
	// Programs of one shader that differ in other state usually have the same plan: the plan the
	// helper uses for it, or itself. The GPU thread adds, with m_readers held.
	std::unordered_map<const ResourcePlan*, const ResourcePlan*> m_same_plan;
	std::deque<std::vector<uint32_t>>                            m_gpu_words; // GPU thread adds, see Shader.
	std::vector<uint32_t>                                        m_learned_words; // Scratch.
	std::shared_mutex* const                                     m_readers;
	std::array<std::atomic<uint64_t>, HelperCounts> m_helper_counts {};
	std::array<std::array<std::atomic<uint64_t>, static_cast<size_t>(Seen::Kinds)>, 2> m_early_counts {}; // Draws, dispatches.

	std::array<std::atomic<uint64_t>, 7> m_cuts {};
	std::atomic<uint32_t>        m_cuts_told {0};
	std::unique_ptr<Registers[]> m_registers; // By queue, for the queue's helper only.

	std::mutex m_mutex; // Also for the lists of each helper.
	uint64_t   m_serial  = 0;
	bool       m_stopped = false;
	std::array<std::unique_ptr<Helper>, MaxHelpers> m_helpers; // The second is null if one reads all.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_TABLEREADAHEAD_H_
