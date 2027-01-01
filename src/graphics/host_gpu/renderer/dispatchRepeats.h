#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHREPEATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHREPEATS_H_

#include "common/longFrames.h"
#include "graphics/host_gpu/renderer/perfDiag.h"
#include "graphics/host_gpu/renderer/pipeline/tableReadAhead.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace Libs::Graphics {

struct ShaderStageRuntime;
namespace HW {
struct ComputeShaderInfo;
} // namespace HW

// How often a direct dispatch repeats an earlier one whose resolved shader inputs it could have used, and
// where the GPU thread's time for dispatches goes. Changes nothing but the time. All of it is for the GPU
// thread.
namespace DispatchRepeats {

// KYTY_DISPATCH_REPEATS=1. Not constant for the tests.
inline bool g_enabled = [] {
	const char* value = std::getenv("KYTY_DISPATCH_REPEATS");
	return PerfDiag::g_enabled && value != nullptr && value[0] == '1';
}();

struct Counts {
	// Dispatches with the module, user registers, group counts and mode of an earlier one, compared with
	// the latest such.
	struct Repeat {
		uint32_t same      = 0;
		uint32_t unchanged = 0; // Of these, those whose resolved inputs were the same too.
		uint32_t special   = 0; // Of the unchanged, those that need GPU-written words or an image heap anew.
		uint32_t stamped   = 0; // The page stamps alone tell that what the earlier one read is unchanged.
		uint32_t held      = 0; // TableReadAhead::Holds tells it, the stamped ones among them.
		uint32_t wrong     = 0; // Held, but the inputs are not the same.
		uint32_t unread    = 0; // It is not known where the earlier one read.
	};
	uint32_t              dispatches = 0;
	uint32_t              prepared   = 0; // By another thread, and used.
	std::array<Repeat, 2> repeats {};     // Of one in the same frame; else of one in the frame before.
};

// Why a direct dispatch was not noted for the other threads (CommandProcessor::NoteDispatch).
enum class NotNoted : uint8_t {
	Off,      // Runs are off, or the counts came from memory.
	Unknown,  // Its program was not used lately with these registers.
	Readback, // The program once waited for GPU-written words.
	Program,  // It is skipped or calls code that the GPU selects.
	Count
};
void CountNotNoted(NotNoted why);
[[nodiscard]] const char* Name(NotNoted why) noexcept;
// GPU thread: of the direct dispatch at hand, if it was not noted. Only while slow ones are logged.
inline NotNoted g_not_noted = NotNoted::Off;

// A dispatch whose inputs are resolved. read: what another thread read for it, if that was used.
void Note(TableReadAhead* ahead, const HW::ComputeShaderInfo& regs, const ShaderStageRuntime& stage,
          const uint32_t (&groups)[3], uint32_t mode, const TableReadAhead::Origin* read);
void EndFrame();
// All dispatches since the last call or print.
Counts Take();
void   Print(std::FILE* out);

// gpuBackend.repeatDispatches: why a dispatch could not take over what was done for the one before it. The first
// that holds.
enum class Long : uint8_t {
	None,
	NotPrepared, // By another thread.
	Queue,       // It is of a compute queue of the guest.
	First,       // Of its run, or the one before left nothing to take over.
	Shader,
	Submission,  // One lies between them.
	Buffers,     // One came or went, any, or one of its own is not known yet.
	TakenBack,   // Bytes that the card wrote, any: read back or stored to.
	Ranges,      // Two or more moved.
	Count
};
// What that setting did. All of it but the wrong ones since the last print. GPU thread.
struct ShortCounts {
	uint64_t                                             dispatches = 0;
	std::array<uint64_t, static_cast<size_t>(Long::Count)> why {}; // None: it took the short way.
	uint64_t                                             writes  = 0; // Written ranges that were only repeated.
	uint64_t                                             grouped = 0; // Only the range that moved was compared.
	uint64_t                                             kept    = 0; // Their writes waited for a later stamp.
	uint64_t                                             late    = 0; // Stamps that came after another submission.
	uint64_t                                             wrong   = 0; // Since the start.
};
inline ShortCounts g_short;
// Begins the counts anew.
void PrintShort(std::FILE* out, double frames);

enum class Part : uint8_t {
	Run,      // Around a noted one: its registers, fetching the next.
	Thread,   // Waits for the thread that prepares it.
	Requests, // Ends draw windows and serves other threads.
	Submit,   // Submits what came before it, for an idle card.
	Finished, // Callbacks of work that the card has finished.
	Tables,   // Checks or reads its tables and finds its program.
	Images,   // And samplers and the image heap.
	Buffers,  // Lookups and uploads.
	PageTable, // Uploads what the guest stored where shaders read by address.
	Writes,   // Notes what it writes.
	Barriers, // Its accesses, conflicts and the barrier before it.
	Commands, // Descriptors, image barriers and the dispatch.
	Rest,
	Own, // What is counted here.
	Count
};

// The dispatch that is timed, if one is.
struct Timer {
	bool                                                    on    = false;
	bool                                                    counts = false; // For the means of DISPATCH_TIMES.
	bool                                                    noted = false; // It came as far as Note.
	bool                                                    prepared = false; // Another thread's result was used.
	const char*                                             why = nullptr;    // Or why it was not. A literal.
	Part                                                    part  = Part::Run;
	uint32_t                                                marks = 0;
	uint64_t                                                begun = 0;
	uint64_t                                                since = 0;
	// For the log of slow ones. No shader: it ended before that was known.
	uint64_t                                                shader = 0;
	uint64_t                                                tick   = 0;
	std::array<uint64_t, static_cast<size_t>(Part::Count)> ticks {};
};
inline Timer g_timer;

// The time from here on belongs to the part. Returns the one that ends.
inline Part Enter(Part part) noexcept {
	auto& timer = g_timer;
	if (!timer.on) [[likely]] {
		return part;
	}
	const auto now = Common::LongFrames::Detail::Ticks();
	timer.ticks[static_cast<size_t>(timer.part)] += now - timer.since;
	timer.since = now;
	timer.marks++;
	return std::exchange(timer.part, part);
}

class PartScope {
public:
	explicit PartScope(Part part) noexcept: m_last(Enter(part)) {}
	~PartScope() noexcept { Enter(m_last); }
	PartScope(const PartScope&)            = delete;
	PartScope& operator=(const PartScope&) = delete;

private:
	Part m_last;
};

// Whether dispatches and what else has a SlowScope are logged if they take the thread 0.3 ms or more: along
// with the groups of GpuTimer, whose lines have the same ticks, so that a gap on the card finds its cause.
[[nodiscard]] bool     LogsSlow() noexcept;
// While they are, all dispatches are timed: which parts and shaders take the time. Only parts that count as
// dispatches in COMMAND_THREAD are in the sums, but all are listed. Begins the sums anew.
void                   PrintCosts(std::FILE* out, double frames);
// How many of the shader are in the sums, and how many of them another thread prepared. For the tests.
[[nodiscard]] std::pair<uint32_t, uint32_t> CostsOf(uint64_t shader);
// And how many were not prepared for that reason.
[[nodiscard]] uint32_t                      MissesOf(const char* why, uint64_t shader);
// The lines so far, for the tests.
[[nodiscard]] uint32_t SlowLines() noexcept;

// Logs its lifetime if that is long. Any thread. tick: of the submission it holds up.
class SlowScope {
public:
	explicit SlowScope(const char* name, uint64_t tick) noexcept: m_name(name), m_tick(tick) {
		if (LogsSlow()) [[unlikely]] {
			m_start = Common::LongFrames::Detail::Ticks();
		}
	}
	~SlowScope() noexcept {
		if (m_start != 0) [[unlikely]] {
			End();
		}
	}
	SlowScope(const SlowScope&)            = delete;
	SlowScope& operator=(const SlowScope&) = delete;

private:
	void End() const noexcept;

	const char* m_name;
	uint64_t    m_tick;
	uint64_t    m_start = 0;
};

// Times one in a few of the dispatches in whose scope it is, and all while slow ones are logged.
class TimedDispatch {
public:
	explicit TimedDispatch(bool wanted) noexcept {
		if (wanted && (g_enabled || LogsSlow())) [[unlikely]] {
			m_times = Begin();
		}
	}
	~TimedDispatch() noexcept {
		if (m_times) [[unlikely]] {
			End();
		}
	}
	TimedDispatch(const TimedDispatch&)            = delete;
	TimedDispatch& operator=(const TimedDispatch&) = delete;

private:
	static bool Begin() noexcept;
	static void End() noexcept;

	bool m_times = false;
};

} // namespace DispatchRepeats
} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DISPATCHREPEATS_H_
