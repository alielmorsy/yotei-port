# Bugs fixed in 0.5.1

State: 29 December 2026. Compared with 0.5.0 (`f6521cd`). 0.5.1 is built from `a8eacb3`.

## Overview

| # | Bug | Effect | Fixed in | Certainty |
|---|---|---|---|---|
| 1 | A direct dispatch ran a shader made for an indirect one | Graphics card lost, often at the start | `cf46459` (public `ea1ef07`) | Confirmed by players |
| 2 | The sort for the ray tracing trees relied on the order of the lanes | Endless loop, graphics card lost (Snake den) | `a8eacb3` | Mistake proven, link to the players' hang likely |
| 3 | Images were made with more mip levels than they can hold | Uploads wrote past the image's memory | `4fbd0c0` (public `6e9d19d`) | Bug proven, never shown to cause a crash by itself |

There is also a safety net: three shaders that could loop forever now stop by themselves (`a8eacb3`).

How a lost card looks: `ErrorDeviceLost`, `submit readback failed ... (-4)`, or `Not implemented (result != vk::Result::eSuccess)` in `masterSemaphore.cpp`. The launcher shows code 0x141 for it, but also for every other fatal error, so only the message tells them apart.

## 1. Direct dispatch with the shader of an indirect one

**Cause.** `dispatch_thread_dimensions` has three values: 0 (group counts), 1 (thread counts in the shader data) and 2 (the address of the thread counts). The cache of the last compute programs (`PipelineCache::KnownProgram`, `CanNoteDispatch`, `WhyNotNoted`) kept it as a `bool`, so 1 and 2 were the same. A direct dispatch could get the shader that loads its counts from an address. The card then took the counts themselves as an address and read there.

**Fix.** The exact value is compared (`uint8_t` instead of `bool`).

**Evidence**
- Found by Jackich2 (issue 15), in shader `0x67482eb64d8e430a`.
- roan8624 (issue 12, RTX 5090 D): the first debug build shows the card lost in a direct dispatch of the same shader, reading at `0x100000000`. That is what thread counts of 1 and 1 give when they are taken as an address.
- CorpW (issue 19, RTX 4060): first debug build without this fix lost the card after 33 seconds, in shader `0x6aa4c0aec1b9c5d1` and at the same address. Second debug build with the fix: 22 minutes without a loss.
- Falus01 (issue 21, RTX 5080): crashed after the shaders on 0.5.0, says it works with the second debug build.
- The log of edremix (issue 13, RX 7900 XT) names `0x6aa4c0aec1b9c5d1` as the last new shader before the loss, so AMD cards are probably affected too. Not tested there.

**Affected:** 0.4.0 and 0.5.0. **Test:** `CheckComputeQueueModules`, run by `--shader-cache-only`. It fails without the fix.

## 2. Snake den: endless loop on the card

**Cause.** The game builds its ray tracing trees on the card. First it sorts keys with a radix sort (`0xe3b01d60469434ed`, a second one is `0xf2b8714061a64874`). A lane's place among equal digits comes from what `DS_ADD_RTN_U32` returns. That only works if the lanes of a wave are served in ascending order, as on the console. Vulkan does not promise that order. With keys out of order, a node of the tree can become its own parent. Three later shaders walk from every node up to the root and never arrive.

**Fix.** The place is counted from the lanes below with the same digit, not taken from the result of the atomic (`Translator::AddedByLanesBelow` in `Memory.cpp`). Only for the two sort shaders.

**Safety net (a workaround, not a fix).** Walks up the tree end after as many steps as there are nodes, 4096 at most. For `0xcbe672c242463bc8`, `0xf0e29b98215b1f52` and `0xd43528010570ce1b` (`V_BFE_U32` in `Integer.cpp`).

**Evidence**
- Jackich2 (issue 15) described two of the three loops and saw nodes that are their own parent.
- roan8624 (issue 12): the second debug build, which has fix 1, hangs in `0xf0e29b98215b1f52` right after loading a save in the Snake den.
- In a simulation of the game's shaders, sorted keys never gave a loop. Lanes out of order gave one every time (18 of 18 runs), once with exactly the reported picture. A few rare or small swaps gave none.
- The Snake den was played on an RTX 3070 Ti without a hang, also without this fix. That card seems to keep the order.

**Not proven yet:** that the order of the lanes really differs on the players' cards. The debug build measures it now.

**Tests:** `CheckGuestTreeShaders`, run by `--two-lane-helper-only`.

## 3. More mip levels than an image can hold

**Cause.** A block-compressed texture can be described by its 4x4 blocks and still keep the level count of its texels. A 256x256 texture then becomes a 64x64 image with 9 levels, but such an image only has 7. The uploads of the other two wrote past its memory.

**Fix.** The image gets the levels it can hold, and views of the missing ones show the last one. Creating an image with too many levels in any other way is now an error.

**Evidence**
- The fix comes from the Saros port of KytyPS5 by CarRamRod-963 (`8b4e147b2b`). roan8624 pointed to it in issue 12.
- It happens in the game: in roan8624's log a 1x1 texture asked for 3 levels. It did not happen in any test run here.

**Test:** `--storage-mip-host-only`. It fails without the fix.

## Debug build for lost cards

CMake variable `KYTY_DEBUG_VALID_BUILD`:

| Value | Result |
|---|---|
| `OFF` | Normal build (default). No debug code in it |
| `ON` | Always writes a log, runs the Vulkan validation layer, marks every command on the card, and writes a report when the card is lost |
| `PRETEND` | Like `ON`, and says after 60 seconds that the card is lost. Tests the report without harm |

- The report is at the end of `_kyty.txt`, from `DEVICE LOST`. The short version is under `DEVICE LOST, in short`.
- Other lines to search for: `LEVELS CUT` (bug 3), `TREE CHECK`, `LANE ORDER` and `KEYS OUT OF ORDER` (bug 2), `OUTSIDE`, `VALIDATION ERROR`.
- `VUID-vkCmdDispatch-OpImageWrite-08795 (expected)` is known and harmless.
- It is slow, about 10 FPS in busy scenes, because of validation.
- The validation layer is our own build of version 1.4.335. The official one crashed by itself with this emulator, because it mixes up push descriptors and normal descriptor sets. The change is in `vulkan_layers/changes.patch` of the zip.

| Version | Commit | Has fix |
|---|---|---|
| First | `f38c49d` | 3 |
| Second (online now, on the page of v0.5.0) | `cf46459` | 1, 3 |
| Third (compiles, not packaged yet) | `a8eacb3` | 1, 2, 3 and the tree checks |

**Never overload or crash the card on purpose to test this.** `KYTY_BURN_ON=card` blocked a PC for minutes. Use `PRETEND`.

## Also new in 0.5.1

- New PGO profile from a recording in game version 02.002.000, combined with the earlier one.
- Larger shader list: everything from the list in 0.5.0 plus 4,146 entries.

## Still open

| Issue | Problem | State |
|---|---|---|
| 12, 22 | Snake den | Fix 2 has to be confirmed by players. In issue 22 both crashes were on 0.5.0, so fix 1 may already help |
| 15 | Jackich2 still had a hang after all three of their own changes. Its dump names `0x3a5500cee66e7883` among others | That shader has no loop. A broken tree from bug 2 is possible, not proven |
| 2 | Repeatable crash after the bounty dialogue of Karasu Genzou on 02.002.000 | Not tested with the fixes. A save is attached to the issue |
| 13 | RX 6750 XT: the driver cannot create a pipeline (`shaders.cpp:438`) | Cause unknown |
| 10, 18, 20 | `0xC0000005` right at the start | In 20 the file `cache_ps5/all_shaders.xpps` is missing. 10 and 18: complete logs needed |
| 4, 8, 17 | Missing faces, missing rain, wrong fire light, ghosting | Picture problems, not part of 0.5.1 |

## Thanks

Jackich2 (found bug 1 and two of the endless loops), roan8624, CorpW and Falus01 (logs and tests), CarRamRod-963 (fix 3).
