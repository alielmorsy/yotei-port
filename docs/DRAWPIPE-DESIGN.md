# KytyPS5 Stage A → Stage B `DrawPipe` Design

## 1. Goal and Why Cache-Split A→B Failed

The previous two-thread proposal audited in `research/chunks-1228/agy/REPORT.md` attempted to split renderer caches across two threads (`A` owning `PipelineCache`/`TextureCache`/`ImageHeap`/`ResolveCache`, `B` owning `BufferCache`/barriers/`CommandRecorder`). That design is structurally dead because every `DrawIndex` and `DispatchDirect` ping-pongs between caches (`ImageHeap` tables in GPU-dirty buffers `642/f`, GPU-written SRT readbacks `315/f`, `Image::backing.state` & `HeapLeave` `276/f`, `NoteWriteToImages` `3,704/f`), exceeding the break-even wait budget by an order of magnitude.

This design follows TOport/shadPS4's proven `DrawPipe` architecture (`vk_draw_pipe.h` / `vk_rasterizer.cpp`), adapted to KytyPS5's decoded hardware register model and PS5 command-processor hazards:

- **Stage A (`GuestGpu::ThreadRun`)** ONLY decodes PM4, maintains the live register file (`HW::Context`, `HW::UserConfig`, `HW::Shader`) and per-CP state, tracks coarse register dirty bits, and pushes 64-byte-aligned delta packets into a lock-free SPSC ring.
- **Stage B (`DrawPipe::Run`)** **exclusively owns ALL shared renderer caches and recording state** while packets are in flight: `PipelineCache` (including `TableReadAhead`), `BufferCache`, `TextureCache`, `ImageHeap`, `ResolveCache`, `SamplerCache`, `DescriptorHeap`, `OcclusionQueries`, `RayTracing`, `MemoryTracker`, `PageManager`, `CommandScheduler`, and `CommandRecorder`.
- **Zero cross-cache lock fights.** Whenever Stage A needs to execute a non-pipelined packet or service a guest request, it calls `DrawPipe::Drain(reason)` first. Once `consumed == head` (acquire-release synchronized), Stage B is idle and Stage A temporarily holds exclusive cache ownership, just as before.

Default is **`KYTY_DRAW_PIPE=0`** (disabled; near-zero overhead via a single pointer/flag check). Set **`KYTY_DRAW_PIPE=1`** to enable.

---

## 2. Exact Stage A vs Stage B Boundary

| Responsibility | Stage A (PM4 Decode Thread) | Stage B (Draw/Dispatch Recording Thread) |
|---|---|---|
| PM4 fetch, header decode, `IT_INDIRECT_BUFFER` call/chain stack, predication skip | **Exclusive** | Never touches |
| Guest queue selection (`m_queues`), `WAIT_REG_MEM`, `MEM_SEMAPHORE`, `COND_EXEC`, `REWIND` | **Exclusive** (after `Drain`) | Never touches |
| Live register file (`HW::Context`, `HW::UserConfig`, `HW::Shader`) & dirty mask | **Exclusive** | Shadow copy (`m_pipe_ctx`, `m_pipe_ucfg`, `m_pipe_sh`) updated via delta packets |
| `BufferCache`, `TextureCache`, `ImageHeap`, `ResolveCache`, `PipelineCache`, `TableReadAhead` | Only when Stage B is drained | **Exclusive** while packets are in flight |
| `CommandScheduler`, `CommandBuffer`, `DynamicState`, `CountWork`, `PopBeforeWork`, `CommandRecorder` | Only when Stage B is drained | **Exclusive** while packets are in flight |
| `PageManager::CloseLateHere(true)` | Set on startup | Set on startup (cleared on exit) |
| `GuestGpu::IsGpuThread()` | `true` (`g_gpu_state != nullptr`) | `true` (`DrawPipe::OnStageB()`) |

### Why `GuestGpu::IsGpuThread()` Must Return `true` on Stage B

In KytyPS5, `GuestGpu::IsGpuThread()` is checked at ~20 sites across `BufferCache::ReadMemory`, `RenderContext::HandleFault` / `WaitWriteBacks`, `PipelineCache::ReadShaderGuestMemory`, `CommandScheduler`, `CommandRecorder`, and `LibKernel::Memory` (`TryReadBufferBacking`, `NeedsGpuReadback`, `ReadGuestMemory`, `CompareTableWords`). Returning `true` on Stage B ensures:
1. Stage B never routes readbacks through `SendReadbackSync` back to Stage A (which would deadlock during `Drain()`).
2. Stage B uses the direct GPU-thread readback, writeback-wait, plain table read, and `CommandRecorder` routing paths.
3. Because Stage A drains before touching any cache or servicing `ProcessCommands()`, Stage A and Stage B never execute cache-owning code concurrently.

---

## 3. SPSC Ring & 64-Byte-Aligned Delta Packet Layout

### Ring Mechanics (`DrawPipe`)
- **Capacity:** 16 MiB (`16ull << 20`, power-of-two, `head` and `consumed` are monotonic `uint64_t` byte offsets masked with `Capacity - 1`).
- **Alignment:** Every ring slot is rounded up to **64 bytes** (`(size + 63) & ~63u`) so packet headers never straddle cache lines and Stage A/Stage B never false-share adjacent slots.
- **Wrap marker:** If `offset + aligned_size > Capacity`, Stage A waits for space to reach the end of the ring, writes `Header{size = 0, payload = 0}`, advances `head` to the next `Capacity` boundary, and publishes with `memory_order_release`. Stage B sees `header->size == 0`, advances `at` to the boundary, updates `consumed` with `memory_order_release`, and wraps to offset 0.
- **Memory ordering:**
  - Stage A writes packet bytes, then `published.store(head, std::memory_order_seq_cst)`. If `sleeping.load(std::memory_order_seq_cst)` is true, it increments `wake` (`seq_cst`) and calls `wake.notify_one()`.
  - Stage B reads `published.load(std::memory_order_acquire)`, executes the handler, then `consumed.store(at, std::memory_order_release)`.
  - Spin-then-sleep on Stage B: spins with `_mm_pause()` for `KYTY_DRAW_PIPE_SPIN_US` (default `150` us on >=12 logical cores, `50` us otherwise), then uses `std::atomic<uint32_t>::wait()` with the `seq_cst` store-load Dekker pattern (`sleeping=true` → recheck `published == at && !stop_requested` → `wake.wait(seen)`) so no wakeup can be lost.
  - Backpressure: `WaitForSpace` spins with `_mm_pause()` (yielding after 4096 spins) until `(at + size) - consumed.load(acquire) <= Capacity`.
  - `Drain(reason)`: fast-path checks `consumed.load(acquire) == head` and returns immediately with zero contention; otherwise spins with `_mm_pause()` (yielding after 4096 spins) while recording drain count and nanoseconds by reason.

### Register Delta Encoding
Unlike shadPS4's flat 208 KiB register array, KytyPS5 stores decoded structs:
- `HW::Context` (~3.5 KiB)
- `HW::UserConfig` (~32 B)
- `HW::Shader` (`VertexShaderInfo` + `PixelShaderInfo` ~610 B; `ComputeShaderInfo` ~200 B)

`CommandProcessor` tracks a 4-bit dirty mask (`DirtyContext`, `DirtyUserConfig`, `DirtyGraphicsShader`, `DirtyComputeShader`) plus `m_pipe_synced`:
- On the first packet after a `Drain()` (or queue switch / reset), Stage B's shadow registers are synced from Stage A's live registers (`DirtyAll` or explicit full sync).
- On subsequent draws within the same render pass (where only `IT_SET_SH_REG` user SGPRs change), `DirtyContext` and `DirtyUserConfig` are `0` — a draw packet copies only `VertexShaderInfo + PixelShaderInfo` (~610 B) + `DrawIndexArgs` (~64 B), under 768 bytes total.
- A direct compute dispatch (`DispatchDirect`) only needs `ComputeShaderInfo` (~200 B) when `DirtyComputeShader` is set — it never copies `HW::Context` or VS/PS registers.

### Packet Types (MVP)
```cpp
enum class DrawPipePacketKind : uint8_t {
    DrawIndex = 0,     // Direct or GPU-record indirect indexed draw
    DrawAuto  = 1,     // Direct or GPU-record indirect non-indexed draw
    DispatchDirect = 2 // Direct compute dispatch
};
```
Each packet contains:
- Fixed header (`kind`, `dirty_mask`, `opcode`, `async_compute`, `packet_ptr` for `TableReadAhead::NextPacket`, `cp_ptr` / `queue_id`, `args` union for `DrawIndexArgs` / `DrawAutoArgs` / `DispatchArgs`).
- Followed by optional 8-byte-aligned register delta blobs in fixed order: `[HW::Context]`, `[HW::UserConfig]`, `[VertexShaderInfo + PixelShaderInfo]`, `[ComputeShaderInfo]`.
- Because `HW::Context`, `HW::UserConfig`, `HW::Shader` are all trivially copyable POD-like structs (verified via `static_assert`), serialization is pure `std::memcpy`.

---

## 4. PS5-Specific Hazards and Exact Rules

| Hazard / Feature | Exact Rule in `DrawPipe` MVP |
|---|---|
| **`WAIT_REG_MEM` / `WAIT_REG_MEM_64` / `MEM_SEMAPHORE` / `REWIND`** | Not pipelined. Stage A calls `Drain(ReasonWait)` before executing so all prior work is recorded, `EndDrawWindow`/`NoteBdaCause` is ordered, and label/memory polls see exact state. |
| **`RELEASE_MEM` (labels, GL2 writeback, interrupts)** | Not pipelined. Stage A calls `Drain(ReasonReleaseMem)` before `WriteBackImages`, `AfterCompute`, `StoreEndOfPipe`, or `DeferPriorityOperation`. |
| **`COND_EXEC` & `SET_PREDICATION`** | Not pipelined. Stage A calls `Drain(ReasonCondExec / ReasonPredication)` before reading predicates or publishing occlusion queries. |
| **Indirect draws (`DrawIndirectMulti`)** | **GPU-record indirect draws** (where `gpu_records && count_addr == nullptr && max_count_or_count != 0 && (!indexed \|\| m_index_buffer_size != 0) && !IndirectDrawMayNeedCpu(...)`) are pipelined as `DrawIndex`/`DrawAuto` packets. **CPU-fallback or GPU-count indirect draws** call `Drain(ReasonIndirectDraw)` and run on Stage A (so `PatchIndirectDrawOffsets`, `m_counted_draws`, `CanRead` stay exact). |
| **Indirect dispatches (`DispatchIndirect`)** | Not pipelined in MVP. Stage A calls `Drain(ReasonIndirectDispatch)` because `DispatchIndirect` may read GPU-written counts on CPU (`CanRead`), suspend the queue, or re-enter `DispatchDirect`. |
| **`DMA_DATA`, `WRITE_DATA`, `COPY_DATA`, `ACQUIRE_MEM`, `PFP_SYNC_ME`, `EVENT_WRITE`, `GET_LOD_STATS`, `PSSR`, `Flip`, `WaitFlipDone`** | Not pipelined in MVP. Stage A calls `Drain(opcode)` before executing. |
| **GPU-written SRTs (`SUSPENDED_QUEUES` / `ReadbackSrt`)** | Stage B cannot suspend Stage A's `Pm4Execution`. Therefore: (1) `DispatchDirect` is only pipelined when `execution.m_missing_inputs.empty()` (and `KYTY_DRAW_PIPE_DISPATCH != 0`, default `1`); (2) Stage B calls `RenderExecutor::DispatchDirect(..., /*missing=*/nullptr, nullptr)`. If an unexpected GPU-written SRT word is hit on Stage B, `BufferCache::ReadMemory` performs a blocking GPU-thread readback directly on Stage B without deadlocking (same-queue writes are already on Stage B's scheduler; cross-queue sync already drained at `WAIT_REG_MEM`). |
| **Async compute queues (`KYTY_ASYNC_COMPUTE` / `queue_id >= 1`)** | Stage A drains at every submission boundary (`GuestGpu::Process` exit, `BeginList`, `BufferFlush`, `SuspendPoint`, and before `FindsReadyCompute` yields). Within a slice, all packets share one `CommandProcessor` and `queue_id`. `RunsOnComputeQueue` and `OpenCompute()` run exclusively on Stage B. `CS_PARTIAL_FLUSH` (`IT_EVENT_WRITE`) drains before checking `ComputeBehind()`. |
| **Guest readback / signal requests (`SendCommand`, `SendCommandSync`, `SendReadbackSync`)** | In `ProcessPm4`, Stage A checks `m_pending_commands.load(acquire) != 0`; if non-zero, it drains Stage B (`Drain(ReasonGuestRequest)`) and runs `ProcessCommands()`. In `ThreadRun`'s `if (command)` branch, Stage A also drains before running `command()`. If Stage B blocks inside `BufferCache::ReadMemory` and calls `ProcessReadbacks()`, Stage A is either decoding PM4 or draining, so `RunReadback(*req, true)` runs exclusively on Stage B with zero race on `req->done`. |
| **`TableReadAhead`** | `TableReadAhead::NextPacket` mutates cursor state (`m_list->packet`, `m_list->number`). For pipelined draws/dispatches, Stage A skips `NextPacket` and passes `(packet, opcode)` in the ring packet; **Stage B** calls `read_ahead->NextPacket(packet, opcode)` right before recording. For non-pipelined packets (after `Drain`), Stage A calls `NextPacket` as before. Zero concurrent access. |
| **`DrawRuns` interaction** | In MVP, when `KYTY_DRAW_PIPE=1`, `RenderContext::InitializeGpu` does not spawn `DrawRuns` (mutually exclusive) so Stage A never touches `PipelineCache` or `BufferCache::DrawWindow()`. In v2, Stage B can feed `DrawRuns` from the ring without stalling Stage A. |
| **Shutdown lifecycle** | In `GuestGpu::Shutdown()`, `m_thread` joins first (draining any in-flight packets on exit before `BufferWait()`), and `DrawPipe`'s destructor calls `Drain()`, `request_stop()`, wakes Stage B via `seq_cst` `wake.fetch_add(1)` + `notify_one()`, and joins `std::jthread`. |

---

## 5. `PERF_DIAG` Counters

When `KYTY_DRAW_PIPE=1` and `PerfDiag::g_enabled` is true, `DrawPipe::Print(FILE* out, double seconds, uint64_t frames)` prints once per diagnostic window (alongside `CommandRecorder::Print`):
- `packets/frame` (pipelined draws + dispatches)
- `drains/frame` (drains that actually had to wait on Stage B)
- `stage A wait ms/frame` (time Stage A spent blocked in `Drain` or `WaitForSpace`)
- `stage B busy ms/frame` (time Stage B spent executing packets)
- Top drain reasons by wait time (PM4 opcode or named reason: `GuestRequest`, `QueueSwitch`, `SubmissionEnd`, `IndirectDraw`, `IndirectDispatch`, `Shutdown`, `Other`).

---

## 6. Should `ConstantRing` Be in v1 or v2?

**Defer to v2 (and likely unnecessary in KytyPS5).**
- In TOport/shadPS4, Stage A already resolves `Shader::Info` and walks user-data V# descriptors, so copying small constant buffers (`<= STREAM_THRESHOLD`) into a 32 MiB `ConstantRing` on Stage A requires zero extra cache access.
- In KytyPS5, Stage A does **not** touch `PipelineCache` or walk SRT tables (that lives on Stage B + `TableReadAhead`), so Stage A does not know V# buffer addresses without reintroducing cross-cache coupling.
- Furthermore, KytyPS5 already has `StreamBuffer`, `KYTY_FRONT_COPIES`, `KYTY_UPLOAD_JOBS`, and `KYTY_IN_PLACE`, which already offload buffer copy overhead. Adding a `ConstantRing` in v1 would add complexity and risk with minimal gain.

---

## 7. Honest Expected Gain on Ghost of Yotei `02.002.000`

After PGO + `IN_PLACE` cut `rec` to **4.6–8.7 ms/frame**, and with `CommandRecorder`, `TableReadAhead`, `UploadJobs`, and `DrawRuns` (3 threads) already active:

- **What MVP `DrawPipe` hides:** PM4 packet fetch, header decode, `IT_SET_CONTEXT_REG` / `IT_SET_SH_REG` / `IT_SET_UCONFIG_REG` parsing, `IT_INDIRECT_BUFFER` cursor management, and state tracking — roughly **0.5–1.5 ms/frame** on heavy 3,000–6,000 draw/dispatch frames, minus ~0.1–0.3 ms/frame for delta `memcpy` and ring synchronization.
- **vs. `KYTY_DRAW_THREADS=0` (no `DrawRuns`):** Expect **+0.4 to +1.2 ms/frame** saved on CPU-bound heavy frames.
- **vs. default `KYTY_DRAW_THREADS=3` (`DrawRuns` on):** Expect **~0 ms (range -0.5 to +0.5 ms/frame)** in MVP, because disabling `DrawRuns` trades 3-thread parallel shader/buffer-range/lookahead preparation for 1-thread Stage A/B overlap.
- **Real strategic value of this MVP:**
  1. Establishes a clean, race-free, single-cache-owner Stage A → Stage B foundation with zero cross-cache locks.
  2. Provides exact `PERF_DIAG` breakdown of `Stage A wait` vs `Stage B busy` and top drain-causing PM4 opcodes on Ghost of Yotei.
  3. Unlocks **v2** (Stage B feeding `DrawRuns` directly from the `DrawPipe` ring, giving *both* continuous Stage A PM4 streaming *and* 3-thread `DrawRuns` preparation without 128-draw batch stalls).
