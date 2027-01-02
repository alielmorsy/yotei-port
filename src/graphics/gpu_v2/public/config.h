#pragma once

#include <cstdint>

namespace Kyty::GpuV2 {

enum class PushDescriptorMode : uint8_t {
	Off         = 0, // Always push full set-0 bindings.
	Incremental = 1, // Skip unchanged sampled-image/sampler bindings on set 0.
	Verify      = 2, // Push incrementally and compare the resulting state with a full push.
};

// Set by the "gpuBackend" group of config.json and the --gpu-* options, never by the environment.
struct GpuV2Config {
	// Video memory slabs.
	uint32_t device_block_mb        = 16; // 4..64 MiB.
	bool     strict_budget_gc       = true;
	uint32_t vram_budget_mb         = 0;    // At most; 0 is as much as the system offers.
	// GPU-written images stay until their memory is unmapped or the card is full.
	bool     keep_render_targets    = true;
	bool     enable_memory_priority = true; // VK_EXT_memory_priority, where the driver has it.
	// Of textures in system memory that the driver keeps on the card, 0..100. Buffers and targets have 100, and
	// 50 is what the memory of DLSS and of the driver has.
	uint32_t texture_priority       = 50;
	uint32_t upload_ring_mb         = 32;   // 4..256 MiB. Only of the demo's executor, no setting.

	// Stage A -> Stage B CommandPipe.
	uint32_t pipe_capacity_mb  = 16;  // Power of two, 1..1024 MiB.
	uint32_t pipe_spin_us      = 100; // Spin before the consumer sleeps.
	bool     pipe_enable_stats = true;

	// Execution and scheduling.
	bool               async_compute         = true;
	PushDescriptorMode push_descriptor_mode  = PushDescriptorMode::Off;
	bool               force_descriptor_pool = false; // Even where push descriptors work.
	uint32_t           image_heap_slots      = 1024;  // Of the image heap in set 1, 64..65536.

	// Threads that prepare draws ahead of the GPU thread.
	uint32_t draw_batch        = 2;     // Draws a thread takes at once, 1..8.
	uint32_t draw_worth_waking = 4;     // Draws in a run that sleeping threads are woken for, 1..16.
	uint32_t draw_priority     = 1;     // 0 normal, 1 above normal, 2 highest.
	uint32_t finish_buffers    = 0;     // They also find buffers that are only read: 0 off, 1 on, 2 checked.
	// Runs of noted draws or dispatches go on past a WAIT_REG_MEM that holds already: 0 off, 1 on, 2 checked, which
	// also does by itself what was prepared behind one and compares.
	uint32_t runs_past_waits   = 1;
	// The draw threads make whole recipes of the draws they prepare, with memory of their own for small copies (48 MB).
	// The GPU thread only looks whether one still holds and records it: 0 off, 1 on, 2 checked: draws as with 0, and
	// compares the recipes and the answers about them with what it did itself.
	uint32_t parallel_draws    = 1;
	// A noted dispatch whose buffer ranges are all but one those of the dispatch before it takes over what was done
	// for these, and the writes of dispatches get their submission once for about 16 of them: 0 off, 1 on, 2 checked:
	// everything is done the usual way and the first is compared with it.
	uint32_t repeat_dispatches = 0;
	bool     draw_pipe         = false; // Draws are recorded by a thread of their own. Experimental.
	// Submits recorded work at a change between two consecutive render passes once enough work has
	// gathered and the card is about to run dry, never inside an open pass. Off by default.
	bool     submit_between_passes = true;

	// Memory coherence and readbacks.
	uint32_t fault_window_kb      = 64; // Read back around a page fault, 4..256 KiB; 0 is only the page.
	bool     lazy_linear_readback = true;
	// Images that the CPU reads are copied back before a compute queue's label tells of them, and its reads wait
	// for that. Otherwise at the end of the frame, and the CPU sees old ones.
	bool     prompt_image_readback = true;
	// With graphics.occlusionQueries: the card writes the counters of a query in the order of the packets, so a
	// shader right behind reads them and nothing waits. Otherwise the CPU writes them, too late for such a one.
	bool     queries_on_card       = true;
	// Which lists of the guest's compute queues take their turn at once, as its processor waits for what they
	// write: 0 none, 1 those that write images it reads, 2 also those that write buffers it has waited for. Others
	// may wait for 2 ms. 3 also submits the work on such a buffer ahead of the label that tells of it.
	uint32_t processor_lists_first = 3;
	bool     image_fills          = true; // Clears images by their DCC, as the console does: motion vectors, fur.
	// Storage images that shaders also sample keep one layout, so fewer barriers part the dispatches.
	bool     general_layouts      = false;
	// An upload of bytes stored since a later section of a submission began goes ahead of it if the guest got no
	// signal since, as in the first section. Otherwise each begins another section, with a full barrier.
	bool     signal_sections      = false;
	// Uploads of buffers from 256 KB cross PCIe on the transfer queue into 32 MB on the card, and the graphics
	// queue copies them from there: 0 off, 1 on, 2 checked.
	uint32_t upload_queue         = 0;
	// Small results of compute queues that the processor waits for are also made early, on a second compute queue
	// of the card, if nothing they read can still change: 0 off, 1 on, 2 the game gets the usual ones, and they
	// are compared. Needs async_compute and vmem_load_in_place.
	uint32_t early_results        = 0;
	// Passes of the game's own upscaler that only it reads stay out while DLSS or FSR takes its place.
	bool     skip_unread_passes   = true;
	bool     scalar_publish_ring  = true; // These two are the demo's too.
	uint32_t scalar_ring_slots    = 256;

	// Page protection and page faults of guest memory.
	bool     vmem_late_closes           = true; // Another thread closes pages, several with one call.
	uint32_t vmem_protect_max_gap_pages = 64;   // Closed pages between two others that one call covers, 0..1024.
	// A page opens after its region's lock is given back, so that other pages of the region need not wait.
	bool     vmem_open_unlocked         = true;
	bool     vmem_load_in_place         = true; // Loads beside bytes the GPU wrote leave the page closed.
	bool     vmem_store_in_place        = true; // So do stores.
	bool     vmem_fast_writes           = true; // Copies and fills of the guest's libraries cause no faults.
	// So many of them to one closed page open it, 2..65536. Opening and closing it again are two system calls,
	// and a write to a closed page takes a lock.
	uint32_t vmem_open_after_writes     = 2;
	// A store that faults is made together with those behind it to the same page: 0 off, 1 on, 2 checked.
	uint32_t store_runs                 = 0;
	// Stores of the game that fault often: 0 off, 1 records which, 2 patches and checks them, 3 patches those that
	// passed the check. At most so many, 1..4096.
	uint32_t store_sites                = 3;
	uint32_t store_site_limit           = 400;
	// Loads of the game that wait for data of the card: 1 notes which and for how long, and writes a table at the end.
	uint32_t read_sites                 = 0;
	// A buffer of 8 MB or more that has to grow gets so many percent of its size on top, 0..100. It is made anew
	// and copied each time, and the old ones stay until the card is done with them.
	uint32_t buffer_reserve_percent     = 25;
	// 1: smaller ones that have to grow get their own size on top, from 256 KB on and at most 2 MB, and joining
	// buffers without card-written bytes no longer counts as a write of the card. Those of 8 MB or more then
	// have only bufferReservePercent. 0: as before.
	uint32_t buffer_growth              = 1;
	// Idle textures stay up to so many MB while their blocks of system memory have room, also on a full card: there
	// they give it nothing back. 0 keeps 512 MB, and half on a full card. 0..4096.
	uint32_t kept_textures_mb           = 1024;
	// On a full card buffers and images leave blocks that are mostly holes, a little per frame, so that these can go
	// back: 0 off, 1 on, 2 also compares the contents.
	uint32_t move_blocks                = 1;
	// Unused images that the card wrote leave a full card after so many frames, 0..80. 0: after 20 to 80, as the
	// usage goes. They are written back to the game's memory first, and that can overwrite what the game stores
	// there meanwhile (see GuestGpu::Evict). The fewer frames, the more often such a write back comes.
	uint32_t old_target_frames          = 0;

	// The guest's time stamps tell when the card gets to them, not when the emulator reads their packet. A game
	// that chooses its resolution or effects by them then does as on the console.
	bool true_card_times = false;

	// Correlated CPU/GPU profiling.
	bool     gpu_profile_groups = false;
	bool     gpu_debug_labels   = false;
	uint32_t cpu_sample_stride  = 64; // Samples 1 in N draws and dispatches; 0 is off.
	// With the performance log: samples the game frame thread's RIP at 1 kHz when it runs long. Off by default.
	bool     sample_game_thread = false;
	bool     enable_validation  = false;
};

} // namespace Kyty::GpuV2
