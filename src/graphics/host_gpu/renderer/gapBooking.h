#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GAPBOOKING_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GAPBOOKING_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace Libs::Graphics {

// One non-recording interval on the GPU thread (kind indexes PerfDiag::GpuThreadTime).
struct GpuThreadSpan {
	uint8_t kind     = 0;
	double  begin_ms = 0.0;
	double  end_ms   = 0.0;
};

struct GapBooking {
	double                compute  = 0.0; // Waiting for the compute queue after submission.
	double                recorded = 0.0; // Actively recording what came next before submission.
	double                handover = 0.0; // On its way after submission.
	std::array<double, 4> spent {};       // GpuThreadTime: NoList, Stopped, Wait, Request.
};

struct GapInput {
	double idle_card_ms  = 0.0; // Previous submission end on the card clock, ms.
	double begin_card_ms = 0.0; // This submission begin on the card clock, ms.
	double host_offset   = 0.0; // max(submitted_ms - begin_card_ms) joining card to host steady clock.
	double submitted_ms  = 0.0; // Host steady-clock ms when EndBuffer closed this submission.
	bool   waits         = false; // True when this submission waited on the compute queue timeline.
};

// Attributes one graphics-queue idle gap [idle_card_ms, begin_card_ms] across:
//   1. Post-submit [max(t_idle, submitted_ms), t_begin]: compute wait if `waits`, else handover.
//   2. Pre-submit [t_idle, min(t_begin, submitted_ms)]: exact overlap with recorded GPU-thread spans
//      (covering both between-buffer and in-buffer NoList/Stopped/Wait/Request intervals).
//   3. Remainder of the pre-submit interval: active recording ("recording what came next").
[[nodiscard]] inline GapBooking BookGap(const GapInput&                input,
                                        std::span<const GpuThreadSpan> spans) noexcept {
	GapBooking out {};
	if (input.begin_card_ms <= input.idle_card_ms) {
		return out;
	}
	const double t_idle  = input.idle_card_ms + input.host_offset;
	const double t_begin = input.begin_card_ms + input.host_offset;
	const double split   = std::clamp(input.submitted_ms, t_idle, t_begin);
	const double post    = t_begin - split;
	if (input.waits) {
		out.compute = post;
	} else {
		out.handover = post;
	}
	const double pre = split - t_idle;
	if (pre <= 0.0) {
		return out;
	}
	double rest = pre;
	for (const auto& span: spans) {
		if (rest <= 0.0) {
			break;
		}
		if (span.kind >= out.spent.size() || span.end_ms <= span.begin_ms) {
			continue;
		}
		const double from = std::max(t_idle, span.begin_ms);
		const double to   = std::min(split, span.end_ms);
		if (to > from) {
			const double part = std::min(rest, to - from);
			out.spent[span.kind] += part;
			rest -= part;
		}
	}
	out.recorded = rest;
	return out;
}

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GAPBOOKING_H_
