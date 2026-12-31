#pragma once

#include "graphics/gpu_v2/public/types.h"

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

// Reads the chunk.trace files that the LEGACY renderer writes with KYTY_CHUNK_TRACE (the format is described in
// host_gpu/renderer/chunkTrace.h) and turns their frames into work for IGpuBackend.
//
// The shaders of the V2 backend take fewer bindings than those of the game, so a command keeps the first ones
// that fit, and TraceFrameStats counts the rest:
//   draw      buffer 0: the first one read. Images 1..4: the first ones read. Target: the first one written.
//   dispatch  buffer 0: the first one written, buffer 1: the first one read. Image 2: the first one read.
//             One that writes only images or nothing logged writes to a stand-in buffer of the image or its own.
namespace Kyty::GpuV2 {

struct TraceOptions {
	uint32_t max_frames  = 1;
	uint32_t skip_frames = 0; // The first frames of a trace are often from loading.
	uint64_t arena_base  = 0x1000'0000; // A multiple of the page size.
	uint64_t arena_bytes = 64ull << 20u;
};

enum class TraceOp : uint8_t { Draw, Dispatch, Upload };

struct TraceCommand {
	TraceOp  op    = TraceOp::Draw;
	uint32_t index = 0; // In the list of this kind.
};

struct TraceDispatch {
	DispatchDesc desc;
	bool         indirect = false; // The trace does not know the counts, so desc has 1x1x1.
};

// Of the game's own frame, before anything was left out.
struct TraceFrameStats {
	uint64_t frame              = 0;
	uint64_t length_ns          = 0;
	uint32_t draws              = 0;
	uint32_t dispatches         = 0; // With the next two.
	uint32_t indirect           = 0;
	uint32_t async              = 0;
	uint32_t buffer_uploads     = 0;
	uint64_t buffer_upload_size = 0;
	uint32_t image_uploads      = 0; // By the CPU. They are not replayed.
	uint64_t image_upload_size  = 0;
	uint32_t image_barriers     = 0;
	uint32_t render_passes      = 0;
	uint32_t submits            = 0;
	uint64_t wait_ns            = 0;
	uint32_t left_out_buffers   = 0; // Bindings without a place in the replay.
	uint32_t left_out_images    = 0;
};

struct TraceFrame {
	TraceFrameStats            stats;
	std::vector<DrawDesc>      draws;
	std::vector<TraceDispatch> dispatches;
	std::vector<UploadDesc>    uploads;  // The CPU stored these bytes before.
	std::vector<TraceCommand>  commands; // All of them in the order of the game.
};

struct TraceReplay {
	std::vector<TraceFrame> frames;
	uint32_t                image_count    = 0; // Their ids are 1..image_count.
	uint32_t                dropped_frames = 0; // Cut off, as when the game was closed.
	// Map this before the replay. Ranges are shrunk to fit, the same way in all frames: two of them overlap
	// exactly if they did in the game, and their order stays. No gap or part between two ends of ranges is
	// longer than max_piece.
	GuestRange arena;
	uint64_t   max_piece = 0;
};

// False with *err (if given) if the text is no trace, holds no whole frame, or does not fit the arena.
bool ParseTrace(std::istream& in, const TraceOptions& options, TraceReplay& out, std::string* err);
bool LoadTrace(const std::string& path, const TraceOptions& options, TraceReplay& out, std::string* err);

} // namespace Kyty::GpuV2
