#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_WAITLOG_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_WAITLOG_H_

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <optional>

// KYTY_WAIT_LOG=<file>: one CSV line each time a thread other than the command thread waits for data
// the card wrote, with the dispatch or draw that wrote it. research/async-1228/waits.py reads it.
// KYTY_WAIT_LOG_TOUCH=<guest queue>[,...] with it: also one line for each load and store of a guest
// thread that the fault and fast write paths see on bytes last written by a dispatch of these queues,
// and <file>.summary.txt. Pages with such bytes are then kept closed to stores.
namespace Libs::Graphics {
class MasterSemaphore;
} // namespace Libs::Graphics

namespace Libs::Graphics::WaitLog {

inline const bool g_enabled = [] {
	const char* path = std::getenv("KYTY_WAIT_LOG");
	return path != nullptr && *path != '\0';
}();

inline const bool g_touch = [] {
	const char* queues = std::getenv("KYTY_WAIT_LOG_TOUCH");
	return g_enabled && queues != nullptr && *queues != '\0';
}();

inline thread_local uint32_t t_binding = 0; // Of the buffer being bound.
// Inside a logged load (0) or store (1), which then goes the same way again.
inline thread_local bool t_touching[2] {};

inline thread_local uint64_t t_pc      = 0;     // Of the fault being served, or 0.
inline thread_local bool     t_compute = false; // Of the stage whose buffers are being bound.

// Around the handling of a fault of this thread.
struct PcScope {
	explicit PcScope(uint64_t pc) noexcept {
		if (g_enabled) [[unlikely]] {
			t_pc = pc;
		}
	}
	~PcScope() {
		if (g_enabled) [[unlikely]] {
			t_pc = 0;
		}
	}
	PcScope(const PcScope&)            = delete;
	PcScope& operator=(const PcScope&) = delete;
};

// The latest noted write of some bytes. Stores by address are not seen.
struct Writer {
	uint64_t shader  = 0; // Its hash, or 0 for fills, copies and images.
	uint64_t item    = 0; // Draws and dispatches begun up to and with it.
	uint64_t tick    = 0; // Of the submission it was noted for.
	uint32_t queue   = 0; // The guest's.
	uint8_t  kind    = 0; // PerfDiag::Writer.
	bool     compute = false;
	// With KYTY_WAIT_LOG_TOUCH: ReleaseMems of its queue before it, and when it was recorded.
	uint32_t                              release = 0;
	std::chrono::steady_clock::time_point recorded;
};

struct Wait {
	std::chrono::steady_clock::time_point start;
	const char*                           source  = "";
	uint64_t                              address = 0, size = 0;
	// Until the command thread took the request, and in it.
	uint64_t serve_ns = 0, request_ns = 0;
	// This thread's waits for the writing submission, then for the copy, where they are apart.
	std::optional<uint64_t> card_ns, copy_ns;
	std::optional<bool>     submitted; // The writer's submission, when the wait began.
	std::optional<Writer>   writer;
	// Of a load or store: since the writer was recorded, whether its submission is done on the card and
	// the guest has the label after it, and the first 4 bytes before and after.
	std::optional<uint64_t> age_ns;
	std::optional<bool>     finished, labelled;
	std::optional<uint32_t> old_value, new_value;
};

// Around one load or store of a guest thread. Made before it, as it reads the old bytes.
class Touch {
public:
	// data: what a store writes there, if known.
	Touch(bool store, uint64_t vaddr, const void* data) noexcept;
	~Touch() { t_touching[m_store] = false; }
	// It went through, for this many bytes.
	void Done(uint64_t size) const;
	Touch(const Touch&)            = delete;
	Touch& operator=(const Touch&) = delete;

private:
	bool                    m_store;
	uint64_t                m_address;
	const void*             m_data;
	std::optional<uint32_t> m_old;
};
// Whether a dispatch of the watched queues wrote bytes on the pages of these.
[[nodiscard]] bool Watches(uint64_t vaddr, uint64_t size);
// GPU thread: the queue reached a ReleaseMem; later, the guest was given its label.
void NoteRelease(uint32_t queue);
void NoteGiven(uint32_t queue);

// The thread that calls it is the game's main thread.
void NoteSuspendPoint();
// GPU thread: a draw or dispatch was begun; the submission of this tick is made.
void NoteItem();
void NoteSubmit(uint64_t tick, MasterSemaphore& master);
// GPU thread, while the log is on: the card writes these bytes, by PerfDiag::g_writer.
void NoteWrite(uint64_t vaddr, uint64_t size, uint64_t tick, uint32_t queue);
[[nodiscard]] std::optional<Writer> Find(uint64_t vaddr, uint64_t size);
void Log(const Wait& wait);
void Flush();

[[nodiscard]] inline uint64_t NsBetween(std::chrono::steady_clock::time_point from,
                                        std::chrono::steady_clock::time_point to) noexcept {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
}

} // namespace Libs::Graphics::WaitLog

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_WAITLOG_H_
