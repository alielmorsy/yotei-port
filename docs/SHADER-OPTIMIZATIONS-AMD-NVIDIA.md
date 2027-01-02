# AMD + NVIDIA Translated Shader Optimizations & Safety-Checks Audit (`shader-opt-amd-nv`)

- **Worktree**: `KytyPS5-tuned`
- **Branch**: `shader-opt-amd-nv` (branched from `yotei`, merged up to `1a9ad41`, core commit `5652d7e`)
- **Diff Size**: **48 files changed, +2,369 / -375 lines**
- **Target Portability**: Both **AMD** (RDNA2/3/4 on RADV & AMDVLK/Windows) and **NVIDIA** (Turing/Ampere/Ada/Blackwell Vulkan)

---

## 1. Confirmed Bug Fixes

1. **Silent 16-bit / 8-bit truncation bug (`src/graphics/shader/recompiler/ir/passes/ConstantPropagation.cpp`)**
   - `ConvertU32U16(ConvertU16U32(x))` and `ConvertU32U8(ConvertU8U32(x))` previously folded directly to `x`, silently dropping `& 0xffffu` / `& 0xffu` masking because `ConvertU16U32`/`ConvertU8U32` lower to `OpBitwiseAnd` while `ConvertU32U16`/`ConvertU32U8` are no-ops.
   - Fixed to fold to `BitwiseAnd32(x, 0xffffu)` / `BitwiseAnd32(x, 0xffu)` unless upper bits are statically proven zero.
2. **False `DecorationNonUniform` waterfall loops (`src/graphics/shader/recompiler/backend/spirv/spirvEmitterAnalysis.cpp`)**
   - `IsProvablyUniformDescriptorKey` previously handled `SelectU1`/`SelectF32`/`SelectF64` but omitted `SelectU32` (as well as integer min/max and uniform `Phi`s), tagging uniform integer descriptor indices as `NonUniform` and forcing waterfall loops on both AMD (`s_and_saveexec`) and NVIDIA.
   - Fixed by adding `SelectU32`, integer min/max, and shared IR uniformity integration.

---

## 2. Frontend Translation & IR Pass Optimizations

### Pass Pipeline & Rollout Ungating
- **Ungated & generalized `DropOverwrittenHalves`** (`ShaderRecompiler.cpp`, `ir/passes/ActiveValueForwarding.{h,cpp}`): Removed the 1-hash gate and generalized full-width overwrite detection (`0->16`, `16->0`, 4×8-bit, full-width `BitFieldInsert`), eliminating dead VGPR live ranges and false RMW dependencies.
- **Ungated `SplitPieceLoops`** (`ShaderRecompiler.cpp`, `ir/passes/WaveHalves.{h,cpp}`): Removed the 26-hash allowlist so all shaders matching the validated loop shape (with `g_threads_reconverge`) benefit from wave-half loop splitting.
- **Constant-branch CFG pruning** (`ir/passes/DeadCodeElimination.cpp`): Prunes unreachable blocks and dead `Phi` arms when `ConditionalBranch` resolves to a constant predicate.
- **Strengthened `ActiveValueForwarding`** (`ir/passes/ActiveValueForwarding.cpp`): Raised `MaxFacts` from 24 to 64 and improved lane-local tracking so deeply nested divergent branches retain outer EXEC facts without breaking `PieceLoop` invariants.

### Scalar / Uniformity & Subgroup Analysis
- **Shared IR Uniformity Analysis** (`ir/passes/WaveHalves.{h,cpp}`, `ir/Program.cpp`, `ir/passes/ReadLaneElimination.cpp`): Promoted `Graph::FindVarying()` to shared IR uniformity analysis so:
  - Derived uniform pure ALU and `Phi`s are shared across Wave64-on-Wave32 halves.
  - Uniform `ReadFirstLane`, `ReadLane`, and idempotent `SubgroupReduce` ops are eliminated.
  - `ConditionRef(SccZero/SccNonZero)` no longer spuriously marks shaders as requiring `subgroup_vote`.
- **Broadened `WaveReductionMatcher` & Ballot Projections** (`ir/passes/ReadLaneElimination.cpp`, `ir/passes/ConstantPropagation.cpp`): Extended wave-reduction matching to butterfly/XOR patterns, projected `SCC = (Ballot != 0)` to `Any(p)`, and added `BitwiseXor32` to `LaneMaskProjection`.

### GVN, Uniform LICM, Algebraic Folding & Known-Bits
- **Dominator-Tree GVN/CSE & Uniform-Only LICM** (`ir/passes/ConstantPropagation.cpp`): Added dominator-tree value numbering and strictly wave-uniform loop-invariant code motion (restricted to uniform values so divergent hoisting never inflates VGPR/register pressure).
- **Algebraic & Bitfield Identities** (`ir/passes/ConstantPropagation.cpp`, `frontend/translate/Integer.cpp`): Added `(x+c1)+c2`, `x-x`, `x^x`, `x&x`, `BitFieldInsert`/`Extract` folding, `UMax32(a,0)->a`, bit-exact `FPNeg`/`FPAbs` folding, constant-mask `V_BFI_B32` -> `BitFieldInsert`, constant-selector `V_PERM_B32` collapsing (~35 ops -> 1–4 ops), and power-of-2 `UDiv`/`IMul` strength reduction.
- **Known-Bits / Range Pruning** (`ir/passes/MovRelPruning.cpp`, `frontend/translate/Integer.cpp`): Generalized `MovRelPruning` (`UMin32`, `LShr`, `IAdd32`) to shrink `V_MOVRELS`/`V_MOVRELD` select trees and elided provably-in-range shift/lane masks.

### 16-Bit Packed Math, Vector Loads & Dead Exports
- **Shared `UnpackHalf2x16`** (`frontend/translate/Translate.cpp`, `Float.cpp`, `ir/opcodes/ValueOpcodes.*`): Emits a shared `UnpackHalf2x16` in `ReadF16LaneAsF32` (enabling `.x`/`.y` CSE). `NativeFloat16` still leaves `omod != 0` and `V_MED3_F16` to the f32 path, whose rounding and NaN results the guest expects.
- **Native Packed 16-Bit Integer ALU (`Int16Pk*`)** (`frontend/translate/Integer.cpp`, `ir/opcodes/ValueOpcodes.*`): Collapses 8–10 scalar unpack/op/repack ops into native packed `i16vec2`/`u16vec2` IR ops when `shaderInt16` is supported.
- **Vectorized Flat / Scalar Loads & Stores** (`ir/opcodes/ValueOpcodes.*`, `ir/Serialize.h`): Preserves `LoadAddressU32x2/x3/x4` and `StoreAddressU32x2/x3/x4` vector widths through IR.
- **Dead `EXP` Component Masking** (`frontend/translate/Attribute.cpp`): Drops disabled export channel operands so dead export chains are eliminated by DCE.

---

## 3. SPIR-V Backend Optimizations

- **`surgical_fma` Enabled by Default** (`SpirvEmitter.{h,cpp}`, `spirvEmitterAlu.cpp`): Removes blanket `NoContraction` on MADs (48,966 occurrences in `_Shaders/`) while preserving `NoContraction` on depth, BVH, int-convert, floor, and trunc chains — enabling 1-cycle `v_fma_f32` (AMD) and `FFMA` (NVIDIA). Only pixel shaders by default, and only those that leave out no pixel, as a depth pass may discard with another shader (2,887 of 3,425 in a shader list still fuse); compute shaders can place vertices or cull, so they need `KYTY_SURGICAL_FMA=1`. The stages that place vertices keep `NoContraction` even with `--relaxed-shader-float`, since passes that draw the same mesh with other shaders need the same positions.
- **Memory & Aliasing Decorations** (`spirvEmitterModule.cpp`, `SpirvEmitter.cpp`): Added per-binding `NonWritable`, `NonReadable`, and `Restrict` on general `buffers[]` SSBOs and storage images; broadened `SeesOnlyOwnWorkgroup` (no longer bailing on read-only images); scoped `Aliased` per-width rather than array-wide.
- **Vector Load/Store Widening** (`spirvEmitterMemory.cpp`, `spirvEmitterBvh.cpp`): Emits `uvec2`/`uvec4` (`Aligned 8`/`16`) for wide BDA/flat accesses, aligned SSBOs, same-page `LoadIndirectDwords`, `BvhNodeWord`, and explicit-layout `Workgroup` LDS when supported.
- **Dynamic `OpVariable Function`/`Private` Spill Elimination** (`spirvEmitterMemoryHelpers.cpp`, `spirvEmitterMesh.cpp`): Avoids unnecessary local-array spills on small constant ranges and scalarizes 1-element `mesh_data_variable`, preventing `scratch_load` (AMD) and `LDL`/`STL` (NVIDIA).
- **Subgroup Fast Paths & Ballot CSE** (`spirvEmitterFlow.cpp`, `spirvEmitterHelpers.cpp`, `spirvEmitterMemory.cpp`): Emits `OpGroupNonUniformQuadBroadcast`/`QuadSwap*` for DPP quad patterns, `OpGroupNonUniformBroadcastFirst` when `EXEC` is full, per-`(block, exec_id)` `Ballot(exec)` CSE, affine `EmitPermuteU32` fast paths, and scalar `Scc` emission without `GroupNonUniformVote`.
- **SPIR-V 1.6 & `OpDemoteToHelperInvocation`** (`spirvEmitterProgram.cpp`, `spirvEmitterModule.cpp`): Emits `OpDemoteToHelperInvocation` when supported instead of `OpKill`, matching PS5 helper-lane derivative semantics cleanly on both vendors.
- **RT / BVH / BDA Hoisting** (`spirvEmitterBvh.cpp`, `spirvEmitterRayQuery.cpp`, `spirvEmitterTrinity.cpp`, `spirvEmitterMemory.cpp`): Hoists loop-invariant `half` branches out of 4-child `Boxes()` loops, propagates `RayFlags` (`TerminateOnFirstHitKHR`/`OpaqueKHR`) into `OpRayQueryInitializeKHR`, unrolls 8-iteration `DefineBvhStack`, and extends `FindPageBases`/`LookUpNearBase`.
- **Targeted `SPV_KHR_float_controls2`** (`spirvEmitterModule.cpp`, `spirvEmitterAlu.cpp`): Feature-gated per-op fast-math (`FPFastMathMode`) when supported by the device, keeping `surgical_fma` as the universal Vulkan 1.2+ baseline.

---

## 4. Host Vulkan Pipeline & `SPIRV-Tools-opt` Optimizations

- **In-Pipeline `SPIRV-Tools-opt` Fast Linear Pass Subset** (`CMakeLists.txt`, `pipelineCache.{h,cpp}`):
  - Linked `SPIRV-Tools-opt` and added `OptimizeShaderSpirv()` immediately before writing `ShaderStorePath()` (zero cost on disk-cache hits):
    `StripDebugInfo` (Release) / `RedundantLineInfoElim` -> `EliminateDeadConstant` -> `DeadBranchElim` -> `LocalSingleBlockLoadStoreElim` -> `LocalSingleStoreElim` -> `AggressiveDCE` -> `Simplification` -> `AggressiveDCE` -> `CompactIds`.
- **AMD RDNA2+ Native FP16 & Hardware FP32 FTZ** (`vulkanWindow.cpp`, `graphicContext.h`, `pipelineCache.cpp`). Both are off until an AMD card has run them: `advanced.amdNativeFloats` in config.json, `KYTY_AMD_NATIVE_FLOATS=1`, or the launcher's advanced settings. AMD shaders then ask for `DenormPreserve 16`, and the FP32 flush follows the guest's float mode:
  - Unlocked `native_f16_enabled` on AMD (`0x1002u`) alongside NVIDIA (`0x10deu`), keeping `DenormPreserve 16` off NVIDIA (where declaring it disables FP32 FTZ module-wide).
  - Enabled `denorm_flush_f32_enabled` (`ExecutionModeDenormFlushToZero 32`) on AMD when `shaderDenormFlushToZeroFloat32 && denormBehaviorIndependence == eAll`, eliminating 4-op software FTZ32 guards.
- **Full Subgroups & Graphics Subgroup Size Control** (`vulkanWindow.cpp`, `shaders.cpp`, `pipelineCache.cpp`, `pipelineSerialization.cpp`):
  - Unconditionally enabled `features13.computeFullSubgroups`, `features13.subgroupSizeControl`, `features13.maintenance4`, `features13.shaderDemoteToHelperInvocation`, `features13.shaderIntegerDotProduct`, and `device_features.shaderInt16` when supported, plus optional `VK_KHR_maintenance5` and `VK_KHR_shader_float_controls2`.
  - Extracted `compute_local_size` into `ShaderModule` and enabled `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` on compute pipelines whenever `lx % subgroup_size == 0`. Vulkan asks this of X alone, so 8x8 groups do not get the flag.
  - Attached `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` to supported graphics stages.
- **Driver Shader Stats Observability** (`vulkanWindow.cpp`, `shaders.cpp`):
  - Wired opt-in `VK_KHR_pipeline_executable_properties` (`KYTY_PIPELINE_STATS=1`) to log real AMD & NVIDIA driver VGPR/SGPR/spill statistics via `LogPipelineExecutableStats`.

---

## 5. Defensive Safety Checks: Elided, Trustable, and Preserved

### Unconditionally Elided
- Hash-list rollout gates on `DropOverwrittenHalves` and `SplitPieceLoops`.
- Redundant `lane < wave_size` check and `source_exec` shuffle/ballot in `EmitDsMaskedLaneRead` when `exec == true && AllSubgroupLanesExist`.
- Redundant `IsNan(numerator)` and IEEE `FMin`/`FMax` in `DefineBvhIntersect` (operands already validated non-NaN upfront -> `NMin`/`NMax`).
- Provably-in-range shift/lane masks (`& 31u`/`& 15u`).

### Trustable via Vulkan HW Features or Opt-In Environment Flags (All Default `false`)
- **Hardware-backed (auto-enabled when supported)**:
  - `robustImageAccess2`: Branchless direct `OpImageFetch` + `OpSelect(exec, val, 0)` (keeps branch for dynamic descriptor arrays).
  - `ExecutionModeDenormFlushToZero 32` on AMD RDNA2+: Replaces 4-op software FTZ32.
  - `relaxed_float` honored in `EmitF32ToU32`, `EmitConvertF32F64`, `EmitTrigCycleF32`, `V_PK_MIN/MAX_F16` sNaN quieting, `V_SIN/COS_F16`, `V_SQRT/RSQ/LOG_F16`, `V_FRACT`, `V_FREXP`; `native_float_min_max` honored in `EmitMinMaxF64`.
- **Opt-in trust flags** (wired through `pipelineCache.cpp` -> `Spirv::Profile`):
  - `KYTY_TRUST_SSBO_NO_WRAP=1`: Elides 32-bit SSBO prefix-wrap branch diamonds and `OpUDiv` by `stride` when backed by `robustBufferAccess2`.
  - `KYTY_TRUST_ALIGNED_BDA=1`: Elides unaligned 32-bit BDA split-load diamonds (~25+ ops + 2nd page lookup).
  - `KYTY_TRUST_FINITE_RAYS=1`: Elides RayQuery finiteness sanitization (~27 ops/ray) and BVH NaN/Inf checks (off by default; NaN/Inf rays can hang RT cores if a game emits them).
  - `KYTY_TRUST_VALID_VS_POS=1`: Elides the VS `(0,0,0,0)` zero-position clip guard.
- **Additional toggles**:
  - `KYTY_SPIRV_OPT=0`: Disables `OptimizeShaderSpirv` for A/B testing. The shader store tracks it, so stored shaders are made again.
  - `KYTY_PIPELINE_STATS=1`: Enables `VK_KHR_pipeline_executable_properties` logging.

### Must-Keep Guards (Verified Preserved Intact)
- BDA null (`bda != 0`), unbacked page-table (`entry == 0`), and `RecordBdaFault` demand-paging checks.
- `IndirectBufferInBounds` final bounds checks on raw BDA pointers.
- Atomic & Subword-CAS OOB bounds checks (preventing infinite CAS loops / GPU TDR).
- LDS (`Workgroup`) partial-OOB bounds checks, GDS, Scratch (`Function`), dynamic descriptor array, and mesh output bounds checks.
- Per-lane `EXEC` predication on VGPR/memory/atomic ops and mesh indexed-draw `LoadDeviceAddressU32` guards.
- Tessellation Control outer-factor zero-init prologue + barrier.
- Unbounded shift-width masks (`& 31`/`& 63`) and dynamic `BFE` width clamp.
- Driver workarounds: RTX 5090 Compute `ConditionRef` hang fix (`spirvEmitterFlow.cpp`) and NVIDIA 621.01 `DontInline` composite-return fix (`spirvEmitterMemory.cpp`).

---

## 6. Local Verification: OLD (`yotei` `374cc03`) vs NEW (`shader-opt-amd-nv`)

### Unit Test Suite (11/11 Build & Link Cleanly in Release, `clang-cl` + Ninja)
| Test Target | OLD (`374cc03`) | NEW (`shader-opt-amd-nv`) | Notes |
|---|---|---|---|
| `shader_cfg_tests` | PASS (370 ms) | **PASS** (735 ms) | Full `spirv-val`, CFG, GVN, D1/D4, `WriteSharedU32x4` pass |
| `shader_structurize_tests` | PASS (1/1, 45 ms) | **PASS** (1/1, 57 ms) | 0 regressions |
| `shader_vertex_metadata_tests` | PASS (35 ms) | **PASS** (19 ms) | 0 regressions |
| `resource_materialization_tests` | PASS (277 ms) | **PASS** (273 ms) | 0 regressions |
| `resource_tracking_tests` | PASS (127 ms) | **PASS** (113 ms) | 0 regressions |
| `movrel_pruning_tests` | PASS (2/2, 203 ms) | **PASS** (2/2, 205 ms) | 0 regressions |
| `wave_halves_tests` | PASS (12/12, 47 ms) | **PASS** (12/12, 15 ms) | 0 regressions |
| `active_value_forwarding_tests` | PASS (13/13, 40 ms) | **PASS** (13/13, 89 ms) | 0 regressions |
| `scalar_provenance_tests` | PASS (83 ms) | **PASS** (89 ms) | 0 regressions |
| `gpu_blit_shader_tests` | PASS (3/3, 43 ms) | **PASS** (3/3, 13 ms) | 0 regressions |
| `shader_recompiler_compute_tests` | Pre-existing fail at `DrawRuns` | Focused modes **PASS** | Run: piece loops, DPP, relaxed/host float, native F16, min/max, helper lanes, Int16, workgroup visibility, overwritten halves, mesh walk, tessellation, LDS limit, SPIR-V passes, uniform table, draw runs, shader cache. Not run: the whole suite and `--ray-tracing-only`, where a PS5 Pro case loses the device on NVIDIA 621.01 |

### Local SPIR-V Optimization Metrics (137 Ghost of Yotei `_Shaders/*.spv`)
| Benchmark | OLD Baseline | NEW (`shader-opt-amd-nv`) | Delta |
|---|---|---|---|
| **In-pipeline `OptimizeShaderSpirv` pass subset** (137/137 modules, 0 failures) | 17,225,312 B / 866,068 insts | **16,529,472 B / 828,914 insts** | **-4.04% bytes / -4.29% insts** (0 cache-hit cost) |
| **`spirv-opt -O --strip-debug` ceiling** (largest CS shaders) | Up to 137,346 insts/shader | **-17.2% to -28.1% insts** | Up to **-23,587 insts** removed from a single CS shader |
| **Upstream IR + SPIR-V + Host wins** (stacked on top of post-pass) | 48,966 blanket `NoContraction`, 33,846 FP16 pack/unpack, AMD SW FTZ32, false `NonUniform` on `SelectU32`, scalar BDA/FLAT, no `eRequireFullSubgroups` | Default `surgical_fma`, AMD+NV native FP16 + AMD HW FTZ32, fixed `SelectU32` uniformity, GVN+LICM, `U32x2/x4` BDA/FLAT, `Ballot` CSE, `eRequireFullSubgroups` where X allows it | Ready for live AMD + NVIDIA GPU A/B testing |

---

### Not verified yet
- Any AMD card. All 8,986 modules of a shader list compile and pass `spirv-val` with an AMD profile (`shader_recompiler_compute_tests --list-spirv <list> <folder> amd`), but none has run on one.
- The Vulkan validation layers.

---

### GPU time
RTX 3070 Ti, driver 621.01, 2560x1440 with DLSS, native ray tracing and frame generation, default options, both builds with the same settings. Time the card was busy per frame (`CARD_BUSY`):

| Scene | `yotei` 875fb9d | This branch |
|---|---|---|
| At the inn | 44.7, 45.4 and 46.6 ms (18.6 to 19.5 FPS) | 41.4 and 42.6 ms (20.5 to 21.0 FPS) |
| Intro | 22.1 ms | 21.7 ms |
| Lighter still scene | 34.0 ms | 33.1 ms |

The camera at the inn was not the same in every run, so take the gain there as about 5 to 10 %. Measured before pixel shaders that discard went back to strict maths.

---

## 7. Modified File Inventory (core commit)

- **Build & Host / Vulkan (7)**: `CMakeLists.txt`, `src/graphics/host_gpu/graphicContext.h`, `src/graphics/host_gpu/renderer/pipeline/pipelineCache.{h,cpp}`, `src/graphics/host_gpu/renderer/pipeline/pipelineSerialization.cpp`, `src/graphics/host_gpu/renderer/pipeline/shaders.cpp`, `src/graphics/presentation/window/vulkanWindow.cpp`
- **Frontend & IR (22)**: `src/graphics/shader/recompiler/ShaderRecompiler.cpp`, `frontend/translate/{Attribute,Compare,Convert,Float,Integer,Translate}.cpp`, `frontend/translate/{Translate,Translator}.h`, `ir/{Program.cpp,Serialize.h}`, `ir/opcodes/ValueOpcodes.{cpp,h,inc}`, `ir/passes/{ActiveValueForwarding,WaveHalves}.{h,cpp}`, `ir/passes/{ConstantPropagation,DeadCodeElimination,MovRelPruning,ReadLaneElimination}.cpp`
- **SPIR-V Backend (17)**: `backend/spirv/SpirvEmitter.{h,cpp}`, `backend/spirv/spirvEmitter{Alu,Analysis,Bvh,Flow,Helpers,Image,Memory,MemoryHelpers,Mesh,Module,Program,RayQuery,Trinity}.cpp`, `backend/spirv/spirvEmitter{Instructions,Internal}.h`
- **Tests (2)**: `tests/ShaderRecompilerComputeTests.cpp`, `tests/shaderCfgTests.cpp`
