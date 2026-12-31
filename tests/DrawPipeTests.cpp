// SPDX-FileCopyrightText: Copyright 2026 KytyPS5 contributors
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/host_gpu/renderer/drawPipe.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using Libs::Graphics::DrawPipe;

void Check(bool value, const char* text, int line) {
	if (!value) {
		std::fprintf(stderr, "DrawPipeTests: line %d failed: %s\n", line, text);
		std::abort();
	}
}
#define CHECK(value) Check((value), #value, __LINE__)

struct TestState {
	std::atomic<uint32_t> started {0};
	std::atomic<uint32_t> stopped {0};
	std::atomic<bool>     saw_stage_b_in_start {false};
	std::atomic<bool>     saw_stage_b_in_stop {false};
	uint64_t              received   = 0;
	uint64_t              checksum   = 0;
	bool                  order_ok   = true;
	bool                  payload_ok = true;
	bool                  stage_b_ok = true;
};

struct TestHeader {
	uint32_t seq;
	uint32_t words;
};

void OnStart(void* ctx) {
	auto& state = *static_cast<TestState*>(ctx);
	state.saw_stage_b_in_start.store(DrawPipe::OnStageB(), std::memory_order_release);
	state.started.fetch_add(1, std::memory_order_release);
}

void OnStop(void* ctx) {
	auto& state = *static_cast<TestState*>(ctx);
	state.saw_stage_b_in_stop.store(DrawPipe::OnStageB(), std::memory_order_release);
	state.stopped.fetch_add(1, std::memory_order_release);
}

void OnPacket(void* ctx, const uint8_t* data, uint32_t size) {
	auto& state = *static_cast<TestState*>(ctx);
	if (!DrawPipe::OnStageB()) {
		state.stage_b_ok = false;
	}
	if (size < sizeof(TestHeader)) {
		state.payload_ok = false;
		return;
	}
	TestHeader hdr {};
	std::memcpy(&hdr, data, sizeof(hdr));
	if (hdr.seq != state.received) {
		state.order_ok = false;
	}
	const uint32_t expected_size = static_cast<uint32_t>(sizeof(TestHeader) + hdr.words * sizeof(uint32_t));
	if (size != expected_size) {
		state.payload_ok = false;
		return;
	}
	const auto* words = reinterpret_cast<const uint32_t*>(data + sizeof(TestHeader));
	for (uint32_t i = 0; i < hdr.words; ++i) {
		const uint32_t expected = hdr.seq * 31u + i * 7u + 1u;
		if (words[i] != expected) {
			state.payload_ok = false;
			break;
		}
		state.checksum += words[i];
	}
	state.received++;
}

void TestRingOrderingWrapAndWakeup() {
	CHECK(!DrawPipe::OnStageB());

	TestState state;
	// Small 4 KiB ring forces frequent wraparounds and backpressure.
	DrawPipe pipe(&OnPacket, &state, &OnStart, &OnStop, 4096u);

	constexpr uint32_t FirstBatch  = 1500u;
	constexpr uint32_t SecondBatch = 500u;
	uint64_t           expected_checksum = 0;

	const auto push = [&](uint32_t seq) {
		const uint32_t words   = (seq * 13u) % 96u; // 0..95 dwords (8..388 bytes payload).
		const uint32_t payload = static_cast<uint32_t>(sizeof(TestHeader) + words * sizeof(uint32_t));
		uint8_t*       out     = pipe.Begin(payload);
		CHECK((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
		const TestHeader hdr {seq, words};
		std::memcpy(out, &hdr, sizeof(hdr));
		auto* dst = reinterpret_cast<uint32_t*>(out + sizeof(TestHeader));
		for (uint32_t i = 0; i < words; ++i) {
			const uint32_t val = seq * 31u + i * 7u + 1u;
			dst[i]             = val;
			expected_checksum += val;
		}
		pipe.Commit(payload);
	};

	for (uint32_t seq = 0; seq < FirstBatch; ++seq) {
		push(seq);
	}
	const uint64_t mark = pipe.Head();
	pipe.Drain(DrawPipe::ReasonSubmissionEnd);
	CHECK(pipe.Idle());
	CHECK(pipe.Reached(mark));
	CHECK(state.received == FirstBatch);

	// Let Stage B transition from spin to sleep, then verify wakeup delivers the second batch.
	std::this_thread::sleep_for(std::chrono::milliseconds(2));

	for (uint32_t seq = FirstBatch; seq < FirstBatch + SecondBatch; ++seq) {
		push(seq);
	}
	pipe.Drain(DrawPipe::ReasonGuestRequest);
	CHECK(pipe.Idle());
	CHECK(state.received == FirstBatch + SecondBatch);
	CHECK(state.order_ok);
	CHECK(state.payload_ok);
	CHECK(state.stage_b_ok);
	CHECK(state.checksum == expected_checksum);

	const auto stats = pipe.GetStats();
	CHECK(stats.packets == FirstBatch + SecondBatch);

	pipe.Stop();
	pipe.Stop(); // Idempotent.
	CHECK(state.started.load(std::memory_order_acquire) == 1u);
	CHECK(state.stopped.load(std::memory_order_acquire) == 1u);
	CHECK(state.saw_stage_b_in_start.load(std::memory_order_acquire));
	CHECK(state.saw_stage_b_in_stop.load(std::memory_order_acquire));
}

} // namespace

int main() {
	TestRingOrderingWrapAndWakeup();
	std::printf("DrawPipeTests: all checks passed.\n");
	return 0;
}
