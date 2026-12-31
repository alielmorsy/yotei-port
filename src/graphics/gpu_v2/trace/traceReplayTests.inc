// Included by tests/GpuV2Tests.cpp.
#include "graphics/gpu_v2/trace/traceReplay.h"

#include <gtest/gtest.h>
#include <sstream>
#include <string>

namespace Kyty::GpuV2::TraceTests {

inline bool Parse(const std::string& text, TraceReplay& replay, TraceOptions options = {.max_frames = 9},
                  std::string* err = nullptr) {
	std::istringstream in(text);
	return ParseTrace(in, options, replay, err);
}

// Like the frames of the game: a dispatch writes what a draw and another dispatch read, and draws share images.
constexpr const char* FRAME = "F 0 81 4 3 1989636000 0\n"
                              "H 0 i19 0\n"
                              "I 300 2 i19 w\n"
                              "T 100000 8063 BufferGc 3c\n"
                              "R 106900 0 Suspend 3c\n"
                              "R 107000 250 GuestCopy\n"
                              "C 200000 b 20031f8000 4000\n"
                              "C 200000 v19 0+1:0+1 cdc3d91c6d0\n"
                              "C 200000 f19\n"
                              "M 200000 c\n"
                              "U 200100 b 20031f8000 4000\n"
                              "U 200200 i19 5048300000 1c0000 c\n"
                              "U 200300 i20 5048300000 1c0000 g\n"
                              "D 200400 900 d p 15x2x1 h3e r20031f8010+20 w50aba11030+398 w7000+4 i19:r:0+1:0+1\n"
                              "D 200500 900 i b 0x0x0 h4f r50aba11100+c i20:w:0+7:0+1\n"
                              "D 200600 900 a - 1x1x1 h50 w50aba113c8+8\n"
                              "D 200700 900 d - 0x0x0\n"
                              "B 201000 1024x1024x1 cdc3d91c6d0 ddc3d91c6d8\n"
                              "G 201100 40500 - ha2 r50aba113c0+8 r9000+1e he5 i19:r:0+1:0+1 t139:w:0+1:0+1 t140:r:0+1:0+1\n"
                              "G 201200 40500 ph ha2 r50aba113c8+8 i19:r:0+1:0+1 i139:r:0+1:0+1 i20:r:0+1:0+1 "
                              "i21:r:0+1:0+1 i22:r:0+1:0+1 i23:r:0+1:0+1 t139:w:0+1:0+1\n"
                              "E 201300\n"
                              "P 201400 46\n"
                              "Q 201500 17\n"
                              "G 201600 1 -\n";

TEST(GpuV2Trace, KeepsOrderBindingsAndCounts) {
	TraceReplay replay;
	std::string err;
	ASSERT_TRUE(Parse(FRAME, replay, {.max_frames = 9}, &err)) << err;
	ASSERT_EQ(replay.frames.size(), 1u);
	EXPECT_EQ(replay.dropped_frames, 0u);
	EXPECT_EQ(replay.image_count, 6u); // 19, 20, 139, 21, 22 and 23. 140 is only a depth test.
	const auto& frame = replay.frames[0];
	const auto& stats = frame.stats;
	EXPECT_EQ(stats.frame, 81u);
	EXPECT_EQ(stats.length_ns, 1989636000u);
	EXPECT_EQ(stats.draws, 3u);
	EXPECT_EQ(stats.dispatches, 4u);
	EXPECT_EQ(stats.indirect, 1u);
	EXPECT_EQ(stats.async, 1u);
	EXPECT_EQ(stats.buffer_upload_size, 0x4000u);
	EXPECT_EQ(stats.image_uploads, 1u);
	EXPECT_EQ(stats.image_upload_size, 0x1c0000u);
	EXPECT_EQ(stats.image_barriers, 2u);
	EXPECT_EQ(stats.render_passes, 1u);
	EXPECT_EQ(stats.submits, 1u);
	EXPECT_EQ(stats.wait_ns, 250u);
	EXPECT_EQ(stats.left_out_buffers, 2u); // w7000 and r9000.
	EXPECT_EQ(stats.left_out_images, 3u);  // t140, i139, which is the target, and i23.

	std::string order;
	for (const auto& command: frame.commands) {
		order += "GDU"[static_cast<size_t>(command.op)] + std::to_string(command.index);
	}
	EXPECT_EQ(order, "U0D0D1D2D3G0G1G2");

	const auto& first = frame.dispatches[0].desc;
	EXPECT_EQ(first.group_x, 15u);
	EXPECT_EQ(first.group_y, 2u);
	EXPECT_EQ(first.buffer_count, 2u);
	EXPECT_TRUE(first.buffers[0].writable && first.buffers[0].binding == 0);
	EXPECT_TRUE(!first.buffers[1].writable && first.buffers[1].binding == 1);
	EXPECT_EQ(first.images[0].binding, 2u);
	EXPECT_TRUE(frame.dispatches[1].indirect && !frame.dispatches[0].indirect);
	EXPECT_EQ(frame.dispatches[1].desc.group_x, 1u);
	EXPECT_TRUE(frame.dispatches[2].desc.async_eligible);
	EXPECT_EQ(frame.dispatches[3].desc.buffer_count, 1u);

	const auto& a = frame.draws[0];
	const auto& b = frame.draws[1];
	EXPECT_EQ(a.shader_hash, (0xa2u << 1u) ^ 0xe5u);
	EXPECT_EQ(a.pass_id, b.pass_id);
	EXPECT_NE(a.pass_id, frame.draws[2].pass_id);
	EXPECT_NE(a.pass_id, first.pass_id);
	EXPECT_EQ(a.images[0].image_id, first.images[0].image_id);
	EXPECT_EQ(b.images[0].image_id, a.images[0].image_id);
	ASSERT_EQ(b.image_count, 5u);
	EXPECT_TRUE(b.images[4].writable && b.images[4].image_id == a.images[1].image_id);
	for (uint32_t i = 0; i < 4; ++i) {
		EXPECT_EQ(b.images[i].binding, i + 1);
		EXPECT_NE(b.images[i].image_id, b.images[4].image_id);
	}
	EXPECT_EQ(frame.draws[2].buffer_count + frame.draws[2].image_count, 0u);
}

TEST(GpuV2Trace, ShrinksAddressesWithoutChangingAnyOverlap) {
	// Ranges that touch, share one byte, hold each other, and are 2 bytes or 1 GiB long.
	const std::vector<GuestRange> game {{0x1000, 0x10}, {0x1010, 0x10}, {0x101f, 2}, {0x1020, 0x40000000},
	                                    {0x2000, 1},    {0x2001, 7},    {0x900000000, 0x3000}, {0x900000ffe, 4}};
	std::string text = "F 0 1 0 0 5 0\n";
	for (const auto& range: game) {
		std::ostringstream line;
		line << "U 1 b " << std::hex << range.address << ' ' << range.size << '\n';
		text += line.str();
	}
	for (const uint64_t room: {uint64_t {0x100}  + 256, uint64_t {64} << 20u}) {
		TraceReplay replay;
		std::string err;
		ASSERT_TRUE(Parse(text, replay, {.max_frames = 1, .arena_bytes = room}, &err)) << err;
		EXPECT_EQ(replay.arena.address, 0x1000'0000u);
		EXPECT_LE(replay.arena.size, room);
		const auto& uploads = replay.frames[0].uploads;
		ASSERT_EQ(uploads.size(), game.size());
		for (size_t i = 0; i < game.size(); ++i) {
			const auto& range = uploads[i].range;
			EXPECT_TRUE(range.address % 4 == 0 && range.size % 4 == 0 && range.size != 0) << i;
			EXPECT_GE(range.address, replay.arena.address);
			EXPECT_LE(range.address + range.size, replay.arena.address + replay.arena.size);
			for (size_t j = 0; j < game.size(); ++j) {
				EXPECT_EQ(range.Overlaps(uploads[j].range), game[i].Overlaps(game[j])) << i << ' ' << j;
				EXPECT_EQ(range.address < uploads[j].range.address, game[i].address < game[j].address);
			}
		}
	}
	TraceReplay replay;
	EXPECT_FALSE(Parse(text, replay, {.max_frames = 1, .arena_bytes = 260}));
	EXPECT_FALSE(Parse(text, replay, {.max_frames = 1, .arena_base = 0x10}));
}

TEST(GpuV2Trace, SameBufferAndImageInAllFrames) {
	const std::string line = " 1 0 1 5 0\nG 1 1 - h1 r805000+40 i9:r:0+1:0+1 t8:w:0+1:0+1\n";
	const std::string text = "F 0" + line + "F 0" + line + "F 0" + line;
	TraceReplay       all;
	TraceReplay       again;
	ASSERT_TRUE(Parse(text, all));
	ASSERT_EQ(all.frames.size(), 3u);
	EXPECT_EQ(all.frames[0].draws[0].buffers, all.frames[2].draws[0].buffers);
	EXPECT_EQ(all.frames[0].draws[0].images, all.frames[2].draws[0].images);
	ASSERT_TRUE(Parse(text, again));
	EXPECT_EQ(all.frames[1].draws[0].buffers, again.frames[1].draws[0].buffers);
	ASSERT_TRUE(Parse(text, again, {.max_frames = 1, .skip_frames = 1}));
	EXPECT_EQ(again.frames.size(), 1u);
	EXPECT_FALSE(Parse(text, again, {.max_frames = 1, .skip_frames = 3}));
}

TEST(GpuV2Trace, CutOffFrameIsDroppedAndABrokenLineIsNamed) {
	const std::string whole = "F 0 1 0 1 5 0\r\nG 1 1 - h1\r\n";
	TraceReplay       replay;
	std::string       err;
	for (const char* rest: {"F 0 2 0 2 5 0\nG 1 1 - h1\n", "F 0 2 0 2 5 0\nG 1 1 - h1\nG 1 1 - h", "F 0 2 0 1 5 0\nG"}) {
		ASSERT_TRUE(Parse(whole + rest, replay, {.max_frames = 9}, &err)) << err;
		EXPECT_EQ(replay.frames.size(), 1u);
		EXPECT_EQ(replay.dropped_frames, 1u);
	}
	for (const char* broken: {"G 1 1 - r10+\n", "G 1 1 - r10\n", "G 1 1 - r10+0\n", "G 1 1 - i5:x:0+1:0+1\n",
	                          "G 1 1 - i5\n", "G 1 1 - q5\n", "G x 1 - h1\n", "G\n", "D 1 1 d - 1x1\n",
	                          "D 1 1 z - 1x1x1\n", "U 1 b 10\n", "G 1 1 - rffffffffffffffff+2\n", "what\n", "\n"}) {
		EXPECT_FALSE(Parse("F 0 1 9 9 5 0\n" + std::string(broken), replay, {.max_frames = 9}, &err)) << broken;
		EXPECT_NE(err.find("line 2:"), std::string::npos) << err;
	}
	EXPECT_FALSE(Parse("", replay));
	EXPECT_FALSE(Parse("G 1 1 - h1\n", replay));
	EXPECT_FALSE(Parse("F 0 1 0 2 5 0\nG 1 1 - h1\n" + whole, replay, {.max_frames = 9}, &err));
	EXPECT_NE(err.find("counts"), std::string::npos) << err;
	EXPECT_TRUE(Parse(whole + "Z 1 of a later version\n", replay));
	EXPECT_FALSE(LoadTrace("no such file", {}, replay, &err));
}

} // namespace Kyty::GpuV2::TraceTests
