#include "graphics/host_gpu/renderer/gapBooking.h"
#include "graphics/host_gpu/renderer/perfDiag.h"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <thread>
#include <vector>

namespace Libs::Graphics {
namespace {

constexpr uint8_t kNoList  = static_cast<uint8_t>(PerfDiag::GpuThreadTime::NoList);
constexpr uint8_t kStopped = static_cast<uint8_t>(PerfDiag::GpuThreadTime::Stopped);
constexpr uint8_t kWait    = static_cast<uint8_t>(PerfDiag::GpuThreadTime::Wait);
constexpr uint8_t kRequest = static_cast<uint8_t>(PerfDiag::GpuThreadTime::Request);

double TotalBooked(const GapBooking& b) {
	return b.compute + b.recorded + b.handover + b.spent[0] + b.spent[1] + b.spent[2] + b.spent[3];
}

// Bug 1: NoList occurring between EndBuffer(K) and BeginBuffer(K+1) must be booked to NoList,
// not leaked into recorded or handover.
TEST(GapBooking, BooksBetweenBufferNoListAndTrueHandover) {
	const GapInput input {
	    .idle_card_ms  = 112.0,
	    .begin_card_ms = 117.2,
	    .host_offset   = 1000.0, // t_idle = 1112.0, t_begin = 1117.2, gap = 5.2 ms.
	    .submitted_ms  = 1117.0, // Handover = 0.2 ms; pre-submit = [1112.0, 1117.0].
	    .waits         = false,
	};
	// Between-buffer NoList ran 1110.5..1115.5 (overlaps [1112.0, 1115.5] = 3.5 ms);
	// active recording ran 1115.5..1117.0 (1.5 ms).
	const std::array<GpuThreadSpan, 1> spans {{{kNoList, 1110.5, 1115.5}}};
	const auto booked = BookGap(input, spans);
	EXPECT_NEAR(booked.spent[kNoList], 3.5, 1e-9);
	EXPECT_NEAR(booked.recorded, 1.5, 1e-9);
	EXPECT_NEAR(booked.handover, 0.2, 1e-9);
	EXPECT_DOUBLE_EQ(booked.compute, 0.0);
	EXPECT_NEAR(TotalBooked(booked), 5.2, 1e-9);
}

// Bug 2: In-buffer NoList at the tail during the actual idle window is not diluted by uniform
// proration, and head NoList while the card was still busy is not billed to the gap.
TEST(GapBooking, UsesExactIntervalOverlapInsteadOfUniformProration) {
	const GapInput input {
	    .idle_card_ms  = 16.0,
	    .begin_card_ms = 20.0,
	    .host_offset   = 1000.0, // t_idle = 1016.0, t_begin = 1020.0, gap = 4.0 ms.
	    .submitted_ms  = 1020.0,
	    .waits         = false,
	};
	// Tail NoList covers the whole idle window [1016.0, 1020.0].
	const std::array<GpuThreadSpan, 1> tail {{{kNoList, 1016.0, 1020.0}}};
	const auto tail_booked = BookGap(input, tail);
	EXPECT_NEAR(tail_booked.spent[kNoList], 4.0, 1e-9);
	EXPECT_NEAR(tail_booked.recorded, 0.0, 1e-9);
	EXPECT_NEAR(tail_booked.handover, 0.0, 1e-9);

	// Head NoList [1010.0, 1014.0] ended before the card ran dry at 1016.0.
	const std::array<GpuThreadSpan, 1> head {{{kNoList, 1010.0, 1014.0}}};
	const auto head_booked = BookGap(input, head);
	EXPECT_NEAR(head_booked.spent[kNoList], 0.0, 1e-9);
	EXPECT_NEAR(head_booked.recorded, 4.0, 1e-9);
	EXPECT_NEAR(head_booked.handover, 0.0, 1e-9);
}

// Bug 3: When waits==true, only the post-submit interval [submitted_ms, t_begin] is compute wait;
// pre-submit NoList and recording stay attributed to what the GPU thread actually did.
TEST(GapBooking, ComputeWaitOnlyCoversPostSubmitInterval) {
	const GapInput late_submit {
	    .idle_card_ms  = 10.0,
	    .begin_card_ms = 15.0,
	    .host_offset   = 1000.0, // t_idle = 1010.0, t_begin = 1015.0, gap = 5.0 ms.
	    .submitted_ms  = 1013.0, // Post-submit wait = 2.0 ms; pre-submit = [1010.0, 1013.0].
	    .waits         = true,
	};
	const std::array<GpuThreadSpan, 1> spans {{{kNoList, 1010.0, 1012.0}}};
	const auto booked = BookGap(late_submit, spans);
	EXPECT_NEAR(booked.compute, 2.0, 1e-9);
	EXPECT_NEAR(booked.spent[kNoList], 2.0, 1e-9);
	EXPECT_NEAR(booked.recorded, 1.0, 1e-9);
	EXPECT_DOUBLE_EQ(booked.handover, 0.0);
	EXPECT_NEAR(TotalBooked(booked), 5.0, 1e-9);

	// Submitted before the card went idle: the whole gap waited for the compute queue.
	const GapInput early_submit {
	    .idle_card_ms  = 10.0,
	    .begin_card_ms = 12.5,
	    .host_offset   = 1000.0,
	    .submitted_ms  = 1008.0,
	    .waits         = true,
	};
	const auto early_booked = BookGap(early_submit, spans);
	EXPECT_NEAR(early_booked.compute, 2.5, 1e-9);
	EXPECT_DOUBLE_EQ(early_booked.recorded, 0.0);
	EXPECT_DOUBLE_EQ(early_booked.spent[kNoList], 0.0);
	EXPECT_DOUBLE_EQ(early_booked.handover, 0.0);
}

TEST(GapBooking, MixedPhasesAndDegenerateCasesPreserveTotal) {
	const GapInput input {
	    .idle_card_ms  = 50.0,
	    .begin_card_ms = 56.0,
	    .host_offset   = 2000.0, // [2050.0, 2056.0]
	    .submitted_ms  = 2055.5, // handover 0.5 ms
	    .waits         = false,
	};
	const std::array<GpuThreadSpan, 4> spans {{
	    {kNoList, 2049.0, 2051.0},  // 1.0 ms overlap
	    {kStopped, 2051.5, 2052.0}, // 0.5 ms overlap
	    {kRequest, 2052.0, 2053.0}, // 1.0 ms overlap
	    {kWait, 2054.0, 2055.0},    // 1.0 ms overlap
	}};
	const auto booked = BookGap(input, spans);
	EXPECT_NEAR(booked.spent[kNoList], 1.0, 1e-9);
	EXPECT_NEAR(booked.spent[kStopped], 0.5, 1e-9);
	EXPECT_NEAR(booked.spent[kRequest], 1.0, 1e-9);
	EXPECT_NEAR(booked.spent[kWait], 1.0, 1e-9);
	EXPECT_NEAR(booked.recorded, 2.0, 1e-9);
	EXPECT_NEAR(booked.handover, 0.5, 1e-9);
	EXPECT_NEAR(TotalBooked(booked), 6.0, 1e-9);

	const GapInput zero_gap {.idle_card_ms = 50.0, .begin_card_ms = 50.0, .host_offset = 2000.0, .submitted_ms = 2050.0};
	EXPECT_DOUBLE_EQ(TotalBooked(BookGap(zero_gap, spans)), 0.0);
}

// Verifies PerfDiag::GpuThreadScope + TakeGpuThreadSpans capture both completed scopes and
// an open outer Request scope split across an EndBuffer call without double-counting nested waits.
TEST(GapBooking, PerfDiagCapturesCompletedAndOpenSpansAcrossSubmit) {
	const bool saved_counts = PerfDiag::t_counts_gpu_thread;
	const bool saved_diag   = PerfDiag::g_enabled;
	PerfDiag::g_enabled           = true;
	PerfDiag::t_counts_gpu_thread = true;
	std::vector<GpuThreadSpan> drained;
	PerfDiag::TakeGpuThreadSpans(drained, FrameChain::Now());

	{
		const PerfDiag::GpuThreadScope idle(PerfDiag::GpuThreadTime::NoList);
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
	std::vector<GpuThreadSpan> first_part;
	std::vector<GpuThreadSpan> second_part;
	{
		const PerfDiag::GpuThreadScope req(PerfDiag::GpuThreadTime::Request);
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
		// Nested scope must not overwrite or double-count the outer Request span.
		{
			const PerfDiag::GpuThreadScope inner(PerfDiag::GpuThreadTime::Wait);
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		PerfDiag::TakeGpuThreadSpans(first_part, FrameChain::Now());
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
	PerfDiag::TakeGpuThreadSpans(second_part, FrameChain::Now());
	PerfDiag::t_counts_gpu_thread = saved_counts;
	PerfDiag::g_enabled           = saved_diag;

	ASSERT_EQ(first_part.size(), 2u);
	EXPECT_EQ(first_part[0].kind, kNoList);
	EXPECT_GT(first_part[0].end_ms, first_part[0].begin_ms);
	EXPECT_EQ(first_part[1].kind, kRequest);
	EXPECT_GT(first_part[1].end_ms, first_part[1].begin_ms);

	ASSERT_EQ(second_part.size(), 1u);
	EXPECT_EQ(second_part[0].kind, kRequest);
	EXPECT_GE(second_part[0].begin_ms, first_part[1].end_ms);
	EXPECT_GT(second_part[0].end_ms, second_part[0].begin_ms);
}

} // namespace
} // namespace Libs::Graphics

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
