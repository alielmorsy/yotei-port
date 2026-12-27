#include "graphics/guest_gpu/command_processor/guestQueryStats.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace Libs::Graphics;

#define CHECK(condition)                                                                           \
	do {                                                                                           \
		if (!(condition)) {                                                                        \
			std::fprintf(stderr, "OcclusionQueriesTests:%d: %s\n", __LINE__, #condition);          \
			std::abort();                                                                          \
		}                                                                                          \
	} while (false)

using Results = std::array<uint64_t, OCCLUSION_QUERY_DBS * 2>;

// The samples a query passed, as ZPass predication sums them; -1 before every counter is written.
int64_t Passed(const Results& results) {
	int64_t samples = 0;
	for (uint32_t db = 0; db < OCCLUSION_QUERY_DBS; db++) {
		const auto begin = results[db * 2];
		const auto end   = results[db * 2 + 1];
		if ((begin & end & OCCLUSION_QUERY_READY) == 0) {
			return -1;
		}
		samples += static_cast<int64_t>(end - begin);
	}
	return samples;
}

void TestCounters() {
	Results results {};
	WriteZPassCounters(results.data(), 100, true);
	CHECK(Passed(results) == -1);
	WriteZPassCounters(results.data() + 1, 100, false);
	CHECK(Passed(results) == 0);
	WriteZPassCounters(results.data() + 1, 142, false);
	CHECK(Passed(results) == 42);
	CHECK(results[0] == (OCCLUSION_QUERY_READY | 100) && results[30] == OCCLUSION_QUERY_READY);

	// A begin clears the end a previous query wrote late, so the query is not ready until its own.
	WriteZPassCounters(results.data(), 142, true);
	CHECK(Passed(results) == -1);
	WriteZPassCounters(results.data() + 1, 150, false);
	CHECK(Passed(results) == 8);
}

void TestStats() {
	using Stats = GuestQueryStats;
	g_guest_markers = false;
	Stats::NoteDump(true);
	Stats::NoteDrawInQuery();
	Stats::NoteDrawInQuery();
	Stats::NoteDump(false);
	Stats::NotePredication(1, 1, 0);
	Stats::NoteStopped();
	Stats::NotePredication(1, 1, 0);
	Stats::NotePredication(0, 3, 1);
	Stats::NotePredicated(Pm4::IT_DRAW_INDEX_2, true);
	Stats::NotePredicated(Pm4::IT_DRAW_INDEX_AUTO, false);
	Stats::NotePredicated(Pm4::IT_DISPATCH_DIRECT, true);
	Stats::NotePredicated(Pm4::IT_WRITE_DATA, false);
	Stats::NotePredication(0, 0, 0);
	CHECK(Stats::Summary() ==
	      "GPU: occlusion queries begun 1, ended 1, draws in them 2 | SET_PREDICATION off 1, by "
	      "query 2, by 64-bit value 1, other 0 (draws unless zero 2, draws if zero 1, without wait "
	      "1, stopped its queue 1) | predicated draws 2 (skipped 1), dispatches 1 (skipped 1), other "
	      "packets 1 (skipped 0)");
	g_guest_markers = true;
	Stats::NoteDump(true);
	CHECK(Stats::Summary().ends_with(" | 1 begun in \"\""));
}
} // namespace

int main() {
	TestCounters();
	TestStats();
	std::puts("Occlusion query tests passed");
}
