#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_

#include "common/config.h"
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
#include "common/emulatorConfig.h"
#endif

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics {

// The pixel shader of smoke in Ghost of Yotei, whose draws tell the size of the particles (CardClock).
// FogReadsPc in Translate.h knows it too.
inline constexpr uint64_t SmokePixelShader = 0x556a66a552ba5339ull;

// The short ways of dispatches. KYTY_DISPATCH_FAST=0 at start takes the long ones instead.
inline const bool g_dispatch_fast = [] {
	const char* value = std::getenv("KYTY_DISPATCH_FAST");
	return value == nullptr || value[0] != '0';
}();

// Indirect dispatches whose arguments are GPU-written thread counts get their group counts on the
// GPU. KYTY_GPU_THREAD_COUNTS=0 at start waits for the arguments and divides them on the CPU.
inline const bool g_gpu_thread_counts = [] {
	const char* value = std::getenv("KYTY_GPU_THREAD_COUNTS");
	return value == nullptr || value[0] != '0';
}();

// Reads of descriptor tables on the GPU thread look for GPU-written bytes only where a page traps
// reads. KYTY_PLAIN_TABLE_READS=0 always looks, 2 looks as well and counts the bytes missed.
inline const int g_plain_table_reads = [] {
	const char* value = std::getenv("KYTY_PLAIN_TABLE_READS");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Tables that keep the last lookups of textures and compute programs hold all of a frame.
// KYTY_LOOKUP_TABLES=0 gives them the size of before. The results are the same.
inline const bool g_lookup_tables = [] {
	const char* value = std::getenv("KYTY_LOOKUP_TABLES");
	return value == nullptr || value[0] != '0';
}();

// A kept texture may lie in two places of its table. With one, those that share a place threw each other out for
// ever, 257 a frame in a village. KYTY_SECOND_PLACES=0 leaves it at one. The results are the same.
inline const bool g_second_places = [] {
	const char* value = std::getenv("KYTY_SECOND_PLACES");
	return value == nullptr || value[0] != '0';
}();

// The image table of a new frame takes over the copy of an older one, also if their sizes differ a
// little, with KYTY_HEAP_MOVES=1; 2 also compares every slot of a copy that moved or changed with its
// table and counts those that are wrong. Off until a game run with 2 has shown none. Not constant for
// the tests.
inline int g_heap_moves = [] {
	const char* value = std::getenv("KYTY_HEAP_MOVES");
	return value == nullptr ? 0 : std::atoi(value);
}();

// Direct dispatches that follow each other are noted like draws (DrawRuns), and other threads find
// their shaders and tables. KYTY_DISPATCH_RUNS=0 turns that off, 2 finds them again on the GPU thread
// and counts the results that differ. Not constant for the tests, nor is the next one.
inline int g_dispatch_runs = [] {
	const char* value = std::getenv("KYTY_DISPATCH_RUNS");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Also notes dispatches whose program once waited for GPU-written words. KYTY_NOTE_READBACKS=2 notes those that
// follow, in the same draw window and with nothing between them, a dispatch of the program that the GPU thread
// did itself, so that its words could be read; 1 notes all. The GPU thread waits in place for the words of one
// that no other thread could prepare. Off: in busy places of the game 2 left up to a quarter of them to the GPU
// thread after all, without a gain. Not constant for the tests.
inline int g_note_readbacks = [] {
	const char* value = std::getenv("KYTY_NOTE_READBACKS");
	return value == nullptr ? 0 : std::atoi(value);
}();

// The draw threads read the tables of a stage themselves if the read-ahead helper has not.
// KYTY_WORKER_READS=0 leaves those stages to the GPU thread, 2 lets the GPU thread find the programs
// of every prepared draw again and counts the results that differ (for dispatches:
// KYTY_DISPATCH_RUNS=2).
inline int g_worker_reads = [] {
	const char* value = std::getenv("KYTY_WORKER_READS");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Before a draw or dispatch that reads by address, the GPU thread closes and uploads the pages the
// guest wrote. A draw thread that prepares the first such one of a run closes them ahead.
// KYTY_CLOSE_FOR_READERS=0 leaves all of it to the GPU thread.
inline const bool g_close_for_readers = [] {
	const char* value = std::getenv("KYTY_CLOSE_FOR_READERS");
	return value == nullptr || value[0] != '0';
}();

// The draw threads also look up the images, samplers and buffers of the draws and dispatches they prepare
// (RenderExecutor::LookUpAhead). KYTY_LOOK_AHEAD=0 leaves that to the GPU thread, 2 lets it look all of
// them up again and counts the ones that differ. Not constant for the tests.
inline int g_look_ahead = [] {
	const char* value = std::getenv("KYTY_LOOK_AHEAD");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Uploads go into a small command buffer ahead of the one being recorded, where they part no dispatches and
// end no render pass, as long as the guest got no signal since that one began: it could not know that
// anything in it is done, so it stored nothing that must stay unseen there. Bytes that a command in it
// writes are uploaded in place as before. KYTY_FRONT_COPIES=0 uploads everything in place, 2 also counts
// ranges of up to 16 KB that a draw or dispatch in it had bound and whose bytes changed. That none did proves
// little: it leaves out larger ranges, reads by address and pages with GPU-written bytes, and it does not
// look at the shader words. Not constant for the tests.
inline int g_front_copies = [] {
	const char* value = std::getenv("KYTY_FRONT_COPIES");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Uploads and copies of shader words put one full barrier before themselves that also orders the pending
// dispatches. KYTY_ONE_BARRIER=0 records the dispatches' own barrier first, and another before the next
// dispatch that writes. There is nothing to compare: the one barrier waits for all that the others do.
inline const bool g_one_barrier = [] {
	const char* value = std::getenv("KYTY_ONE_BARRIER");
	return value == nullptr || value[0] != '0';
}();

// With KYTY_KEEP_BDA_WINDOW=1, dispatches that read by address look for uploads once per draw window, also if
// copies or draws come in between, unless a buffer was made or freed since. Off by default, which looks again
// after every other command: suspected of leaving old data in the picture. 2 looks again too and counts how
// often pages waited that would have been left to the next window.
inline const int g_keep_bda_window = [] {
	const char* value = std::getenv("KYTY_KEEP_BDA_WINDOW");
	return value == nullptr ? 0 : std::atoi(value);
}();

// The group counts made on the GPU of thread counts (above) go to two places in turn, so making them only
// waits for dispatches that write the thread counts. KYTY_THREAD_COUNT_SLOTS=0 uses one place and waits for
// all dispatches before and after.
inline const bool g_thread_count_slots = [] {
	const char* value = std::getenv("KYTY_THREAD_COUNT_SLOTS");
	return value == nullptr || value[0] != '0';
}();

// Additional unconditional full-image compute writers (0x79fc81df74070d1b) skip detile + upload
// when covering the entire single-mip single-sample image. KYTY_FULL_WRITERS=0 leaves only the
// original g_full_writer; 2 keeps uploads and logs unexpected shapes. Not constant for tests.
inline int g_full_writers = [] {
	const char* value = std::getenv("KYTY_FULL_WRITERS");
	return value == nullptr ? 1 : std::atoi(value);
}();

// Decode signed-normalized color formats for buffer-clear image clears (e.g. R16G16Snorm targets
// cleared by 444dcb1ad39517da): dword fills only, never DCC/CMASK register clears.
// KYTY_SNORM_IMAGE_CLEARS=0 turns it off.
inline const bool g_snorm_image_clears = [] {
	const char* value = std::getenv("KYTY_SNORM_IMAGE_CLEARS");
	return value == nullptr || value[0] != '0';
}();

// Where the card has too little shared memory for the guest's LDS, a storage buffer stands in for it. Every
// dispatch gets a place of its own there, so that those the guest does not order overlap. Ghost of Yotei runs
// its fires as dozens of dispatches of one group each. KYTY_LDS_SLICES=0 gives all the same place and lets
// each run alone. While such dispatches overlap, an idle card gets no early submission, which would part them;
// 2 submits all the same. Not constant for the tests.
inline int g_lds_slices = [] {
	const char* value = std::getenv("KYTY_LDS_SLICES");
	return value == nullptr ? 1 : std::atoi(value);
}();

// KYTY_WHOLE_LISTS: what a list of a guest compute queue puts on the card's compute queue is not submitted in pieces
// for a page that the GPU thread has waited for (CommandScheduler::SubmitRecorded). Ghost of Yotei's cloth binds ranges
// of 0.5 MB for writing in which other data lies. One read of that data while a write was under way, such as the
// selector of a texture, made each run of the cloth a submission of its own for up to 256 frames: 20 to 36 per frame
// instead of 5. 0 (default) submits, 1 does not, 3 takes turns of 20 s with 1 and 0 (see Turns). Nothing but the time of
// the submission differs. What it may cost: a GPU thread that waits for such a page again finds it still recorded, see
// "drain" in the line READBACK_PATHS of the log.
// Not constant for the tests.
inline int  g_whole_lists = [] {
	const char* value = std::getenv("KYTY_WHOLE_LISTS");
	return value == nullptr ? 0 : std::atoi(value);
}();
inline bool g_keeps_lists_whole = g_whole_lists == 1; // GPU thread: now.

// An image whose memory a dispatch of the clear shader just filled is cleared at its next use instead
// of being detiled and loaded whole. KYTY_IMAGE_FILLS: 0 loads it, 1 clears, 2 also compares the memory
// with the fill and counts what differs, 3 clears only by DCC, whose memory holds the color in one texel of
// a block: loaded, the others keep what was there before. Ghost of Yotei clears its motion vectors so, to NaN
// (they got no camera motion), and the target of fur and hair that it blends later (magenta fur). Off by
// default. Not constant for the tests.
inline int g_image_fills = [] {
	const char* value = std::getenv("KYTY_IMAGE_FILLS");
	return value == nullptr ? 0 : std::atoi(value);
}();

// KYTY_KEEP_TARGETS=1 keeps what the card renders into in video memory: the collector leaves images whose
// contents only they hold until the card is full, and one that another use of its address replaces stays
// for the next turn. 2 also checks and counts what is wrong. 0 and unset collect and free them as other
// images. Not constant for the tests.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
// From gpuBackend.keep_render_targets, like g_async_compute below.
struct KeepTargetsSetting {
	int forced = -1;
	operator int() const {
		return forced >= 0 ? forced : static_cast<int>(Config::GetGpuBackendConfig().keep_render_targets);
	}
	KeepTargetsSetting& operator=(int value) {
		forced = value;
		return *this;
	}
};
inline KeepTargetsSetting g_keep_targets;
#else
inline int g_keep_targets = [] {
	const char* value = std::getenv("KYTY_KEEP_TARGETS");
	return value == nullptr ? 0 : std::atoi(value);
}();
#endif

// Skip the pre-copy SyncAll barrier in CopyWordsToStream when the command buffer is already synced
// and no pending compute dispatch writes any of the source words. KYTY_SKIP_WORD_SYNC=0 restores
// the unconditional barrier. Not constant for the tests.
inline bool g_skip_word_sync = [] {
	const char* value = std::getenv("KYTY_SKIP_WORD_SYNC");
	return value == nullptr || value[0] != '0';
}();

// The GPU thread fetches what the next draw or dispatch of a run will look up while it records the one before,
// and copies of a kept texture binding only what binding it reads. KYTY_FETCH_AHEAD=0 does neither. Fetching
// changes nothing but the time, so there is nothing to compare.
inline const bool g_fetch_ahead = [] {
	const char* value = std::getenv("KYTY_FETCH_AHEAD");
	return value == nullptr || value[0] != '0';
}();

// Defer BufferFlush across guest queue switches (WAIT_REG_MEM / yield) when not awaiting a
// readback or interrupt, so ready queues share one submit. Default off;
// KYTY_COALESCE_QUEUE_SWITCH=1 enables this. Not constant for the tests.
inline bool g_coalesce_queue_switch = [] {
	const char* value = std::getenv("KYTY_COALESCE_QUEUE_SWITCH");
	return value != nullptr && value[0] != '0';
}();

// Submit recorded work from inside a render pass once the card has run dry. KYTY_SUBMIT_IN_PASS: 0 and
// unset never, 1 always, 3 for 10 s in turn, with a comparison in PERF_DIAG. Not constant for the tests.
inline int g_submit_in_pass = [] {
	const char* value = std::getenv("KYTY_SUBMIT_IN_PASS");
	return value == nullptr ? 0 : std::atoi(value);
}();

// See submit_between_passes in gpu_v2/public/config.h. Tests may assign it.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
struct SubmitBetweenPassesSetting {
	int forced = -1;
	operator bool() const {
		return forced >= 0 ? forced != 0 : Config::GetGpuBackendConfig().submit_between_passes;
	}
	SubmitBetweenPassesSetting& operator=(bool value) {
		forced = value ? 1 : 0;
		return *this;
	}
};
inline SubmitBetweenPassesSetting g_submit_between_passes;
#else
inline bool g_submit_between_passes = false;
#endif

// The draw threads also finish the buffers that a draw or dispatch only reads (BufferCache::PeekReadable), so that
// the GPU thread just takes them. 2 lets it find them itself as well and counts the ones that differ.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
// From gpuBackend.finish_buffers, like g_async_compute below.
struct FinishBuffersSetting {
	int forced = -1;
	operator int() const {
		return forced >= 0 ? forced : static_cast<int>(Config::GetGpuBackendConfig().finish_buffers);
	}
	FinishBuffersSetting& operator=(int value) {
		forced = value;
		return *this;
	}
};
inline FinishBuffersSetting g_finish_buffers;
#else
inline int g_finish_buffers = 0;
#endif

// See runs_past_waits in gpu_v2/public/config.h. Tests may assign it.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
struct RunsPastWaitsSetting {
	int forced = -1;
	operator int() const {
		return forced >= 0 ? forced : static_cast<int>(Config::GetGpuBackendConfig().runs_past_waits);
	}
	RunsPastWaitsSetting& operator=(int value) {
		forced = value;
		return *this;
	}
};
inline RunsPastWaitsSetting g_runs_past_waits;
#else
inline int g_runs_past_waits = 0;
#endif

// See parallel_draws in gpu_v2/public/config.h. Read when a renderer is created. Tests may assign it before.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
struct ParallelDrawsSetting {
	int forced = -1;
	operator int() const {
		return forced >= 0 ? forced : static_cast<int>(Config::GetGpuBackendConfig().parallel_draws);
	}
	ParallelDrawsSetting& operator=(int value) {
		forced = value;
		return *this;
	}
};
inline ParallelDrawsSetting g_parallel_draws;
#else
inline int g_parallel_draws = 0;
#endif

// See repeat_dispatches in gpu_v2/public/config.h. Read when a renderer is created. Tests may assign it before.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
struct RepeatDispatchesSetting {
	int forced = -1;
	operator int() const {
		return forced >= 0 ? forced : static_cast<int>(Config::GetGpuBackendConfig().repeat_dispatches);
	}
	RepeatDispatchesSetting& operator=(int value) {
		forced = value;
		return *this;
	}
};
inline RepeatDispatchesSetting g_repeat_dispatches;
#else
inline int g_repeat_dispatches = 0;
#endif

// See processor_lists_first in gpu_v2/public/config.h. Tests may assign it.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
struct ProcessorListsSetting {
	int forced = -1;
	operator int() const {
		return forced >= 0 ? forced : static_cast<int>(Config::GetGpuBackendConfig().processor_lists_first);
	}
	ProcessorListsSetting& operator=(int value) {
		forced = value;
		return *this;
	}
};
inline ProcessorListsSetting g_processor_lists;
#else
inline int g_processor_lists = 3;
#endif

// See upload_queue in gpu_v2/public/config.h. Tests may assign it before they create a renderer.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
struct UploadQueueSetting {
	int forced = -1;
	operator int() const {
		return forced >= 0 ? forced : static_cast<int>(Config::GetGpuBackendConfig().upload_queue);
	}
	UploadQueueSetting& operator=(int value) {
		forced = value;
		return *this;
	}
};
inline UploadQueueSetting g_upload_queue;
#else
inline int g_upload_queue = 0;
#endif
// Temporary, for measuring. KYTY_UPLOAD_TURNS=1: with upload_queue set, uploads take it for 20 s, then go as with 0 for
// 20 s, and so on (see Turns). The ring, its thread and the sharing of the staging memory stay as with 1.
inline bool g_upload_turns = [] {
	const char* value = std::getenv("KYTY_UPLOAD_TURNS");
	return value != nullptr && std::atoi(value) == 1;
}();

// See early_results in gpu_v2/public/config.h. Read when the device and a renderer are created. Tests may assign it.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
struct EarlyResultsSetting {
	int forced = -1;
	operator int() const {
		return forced >= 0 ? forced : static_cast<int>(Config::GetGpuBackendConfig().early_results);
	}
	EarlyResultsSetting& operator=(int value) {
		forced = value;
		return *this;
	}
};
inline EarlyResultsSetting g_early_results;
#else
inline int g_early_results = 0;
#endif

// See signal_sections in gpu_v2/public/config.h. Tests may assign it.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
struct SignalSectionsSetting {
	int forced = -1;
	operator int() const {
		return forced >= 0 ? forced : static_cast<int>(Config::GetGpuBackendConfig().signal_sections);
	}
	SignalSectionsSetting& operator=(int value) {
		forced = value;
		return *this;
	}
};
inline SignalSectionsSetting g_signal_sections;
#else
inline int g_signal_sections = 0;
#endif

// Lists that the guest sends to its async compute queues run on a compute queue of the card, beside graphics
// work, with KYTY_ASYNC_COMPUTE=1, if ComputeRuns takes them. 0 and unset leave everything on the graphics
// queue. Read when the device is created. Not constant for the tests.
#if KYTY_GPU_BACKEND == KYTY_GPU_BACKEND_V2
// From gpuBackend.async_compute, read when used: the config is loaded after static initialization. Tests
// may assign it.
struct AsyncComputeSetting {
	int forced = -1;
	operator int() const {
		return forced >= 0 ? forced : static_cast<int>(Config::GetGpuBackendConfig().async_compute);
	}
	AsyncComputeSetting& operator=(int value) {
		forced = value;
		return *this;
	}
};
inline AsyncComputeSetting g_async_compute;
#else
inline int g_async_compute = [] {
	const char* value = std::getenv("KYTY_ASYNC_COMPUTE");
	return value == nullptr ? 0 : std::atoi(value);
}();
#endif

// Once every guest queue is stopped and one of them waits for a label held for the compute queue, or for the
// store before which a list is stopped after a CS_PARTIAL_FLUSH, have the graphics queue wait for those
// dispatches on the card and store at once. 0 stops the command processor until they are done. Not constant
// for the tests.
inline int g_async_early_labels = [] {
	const char* value = std::getenv("KYTY_ASYNC_EARLY_LABELS");
	return value == nullptr ? 1 : std::atoi(value);
}();

// For held labels that the guest needs only for the order of work. KYTY_ASYNC_ORDER_LABELS=1: a list that waits
// for its own one gets a barrier on the compute queue instead of a stop, and its short stores of the command
// processor are held like labels. 2 and unset: also, once the command processor has nothing to run, the graphics
// queue waits for the dispatches and the guest gets the held labels at once. 0 does neither. Not constant for
// the tests.
inline int g_async_order_labels = [] {
	const char* value = std::getenv("KYTY_ASYNC_ORDER_LABELS");
	return value == nullptr ? 2 : std::atoi(value);
}();

// A page that the guest stored to is uploaded for shaders that read by address once something could have told the card
// about it, and stays open until then: the next list handed over begins, a wait ends with a value that the GPU thread did
// not store itself, or a packet comes that is no mere order of the card's work (KeepsReleases). What the GPU thread
// stores is due at once. On the console too, a command can count on no other stores. KYTY_RELEASED_UPLOADS=0 uploads all
// of them at every wait, flush and label, and so closes and copies half written pages of lists that are still being
// made. Not constant for the tests.
// shortcut: a shader that finds out by itself that the guest stored something, or an indirect draw whose arguments the
// guest stores without a label, can find the other stores one release late.
inline bool g_released_uploads = [] {
	const char* value = std::getenv("KYTY_RELEASED_UPLOADS");
	return value == nullptr || value[0] != '0';
}();

// A list that ends or stops with nothing recorded since the last submission, for example right after an early
// one, makes no empty submission. KYTY_SKIP_EMPTY_SUBMITS=0 makes it. Not constant for the tests.
inline bool g_skip_empty_submits = [] {
	const char* value = std::getenv("KYTY_SKIP_EMPTY_SUBMITS");
	return value == nullptr || value[0] != '0';
}();

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_DISPATCHFAST_H_
