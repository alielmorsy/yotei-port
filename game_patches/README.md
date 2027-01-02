# Game patches for Ghost of Yōtei (PPSA26344)

All files are for version 01.512.000 of the game, except those that start with `v2.002`. The emulator does not start with a patch for another version.

Pass one with `--game-patch <file>`. Leave the option out to undo it. It can be given several times, but
only the first of two files that change the same place is applied. Use one of the files that set the
resolution. Those for a single effect go with any of them, and with each other.

"Output 2560x1440" below means the game's output is 2560x1440 instead of 4K.

| File | What it does |
|---|---|
| `res1440-render1792x1008-quality.json` | Renders at 1792x1008, output 2560x1440. |
| `res1440-render1664x936-quality.json` | Renders at 1664x936, output 2560x1440. |
| `res1440.json` | Renders at 2560x1440, output 2560x1440. |
| `res1440-render-only.json` | Renders at 2560x1440; output is not changed. |
| `res1080-render-only.json` | Renders at 1920x1080; output is not changed. |
| `v2.002-res1080-render-only.json` | For version 02.002.000: renders at 1920x1080; output is not changed (4K). |
| `v2.002-q60-res1440-render1792x1008.json` | For version 02.002.000: like `q60-res1440-render1792x1008.json`. Not tested in the game yet. |
| `v2.002-q60-res1440-render1792x1008-low.json` | The same with the values of `res1440-strong.json`. Not tested in the game yet. |
| `v2.002-cloth-after-cuts.json` | For version 02.002.000: after a camera cut the game simulates 10 or 50 steps of all cloth in one frame. Now at most 2, so cloth may be seen to settle for a moment. Other frames stay as they are. |
| `v2.002-cloth-iterations.json` | For version 02.002.000: in every frame at most 10 iterations per step of cloth instead of 20, which only cloth near the camera gets, so that it stretches a little more. Cloth for which the game sets a higher number of its own gets 10 as well. |
| `v2.002-ray-tracing-memory.json` | For version 02.002.000: only 128 MB more memory for the ray tracing modes, against the stop with "Insufficient RTGI memory" below 4K output. For launcher 0.4.0, which does not do this itself: switch it on under System. Not tested in the game yet. |
| `q60-res1440-render1792x1008.json` | Like `res1440-render1792x1008-quality.json`, and removes the 30 FPS cap of the Quality mode (up to 60). |
| `q60-res1440-render2560x1440.json` | Like `res1440.json`, and removes the 30 FPS cap of the Quality mode (up to 60). |
| `q60-res1440.json` | The same content as `q60-res1440-render2560x1440.json`. |
| `res1440-lod04.json` | Renders at 2560x1440, LOD scale 0.4; output is not changed. |
| `res1440-level4.json` | Renders at 2560x1440, LOD scale 0.7, 3 sun shadow views instead of 4; output is not changed. |
| `res1440-strong.json` | Renders at 2560x1440, LOD scale 0.2, 2 sun shadow views, no shadows from very small objects, at most 2 lamp shadows instead of 8; output is not changed. |
| `make_perf_patches.py` | Writes the `lod04`, `level4` and `strong` files. |
| `find_patch.py` | Makes these patches for another version of the game from your own `eboot.bin`: `python find_patch.py <eboot.bin> 02.002.000`, one file for each world detail. `--output`, `--render`, `--fps` and `--detail` choose other sizes. Its results are only tested in the game with 01.512.000. |
| `check_patch.py`, `check_perf_patch.py` | Check patch files against your own `eboot.bin`. |

## Origin

The resolution lock and the performance values come from
[Erlou93/KytyPS5-Yotei](https://github.com/Erlou93/KytyPS5-Yotei) (GPL-2.0, author Erlou). The
removal of the 30 FPS cap is our own work. The `credits` field of each file names the exact commit.
