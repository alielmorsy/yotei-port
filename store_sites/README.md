# Recorded store sites

Places in the game's code whose stores often hit a protected memory page. With such a list the emulator can handle them without a page fault each time.

- One file per title and version, named `<title id>_<version>.stores`. A file only fits that version; others need their own recording.
- A file holds offsets, instruction names and lengths, hashes and counts. It holds no code or data of the game, so it may be shared.
- The ones here come with the emulator, in `assets/store_sites`, and are used by default (`gpuBackend.storeSites` 3; 0 turns it off). To use another one, copy it into `_PipelineCache`.
- To record one, set `gpuBackend.storeSites` to 1, play a while in busy places and quit normally. A run with 2 then compares the stores before they are trusted.

Tested by one player in 02.002.000, for 33 minutes.

| File | Places recorded | Checked |
|---|---|---|
| `PPSA26344_02.002.000.stores` | 4,413 | 373 |
