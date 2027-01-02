# config.json

One file holds the settings of the emulator and the launcher. The emulator reads `config.json` in its working directory, or the file given with `--config <file>`. With a game set there, or a game in the folder `game`, it starts without any option.

Later sources win:

1. built-in defaults
2. `config.json`
3. environment variables named `KYTY_...`
4. the command line

An option without a value can also be turned off on the command line: `--no-fullscreen`, `--no-shader-cache`. `--splash` and `--trophy-notifications` undo `--no-splash` and `--no-trophy-notifications`. `kyty_emulator --help` lists all options.

## Rules

- Every setting is optional. `""` means "not set".
- Relative paths count from the folder of `config.json`.
- In paths, write `/` or `\\`, not a single `\`.
- Unknown settings give one warning and are left out.
- A wrong value stops the start with exit code 1 and names the setting.

## Example with every setting

These are the launcher's settings, not the built-in defaults.

```json
{
  "version": 1,
  "game": { "folder": "game", "updateFolder": "", "patch": "game_patch.json", "addContentFolder": "", "language": 1, "skipIntro": true, "userName": "Kyty" },
  "display": { "width": 2560, "height": 1440, "fullscreen": true, "hideCursor": true, "hdr": false, "stretch": false, "presentMode": "Mailbox", "gpu": -1, "vblankFrequency": 60, "flipsWhenReady": false, "maxFps": 0, "reflex": "off", "overlay": true },
  "upscaling": {
    "dlss": { "enabled": true, "folder": "", "preset": "" },
    "fsr": { "enabled": false, "model": "", "folder": "" },
    "frameGeneration": { "enabled": true, "method": "fsr", "multiplier": 2, "maxPercent": 100, "overlayPercent": 50 },
    "streamline": { "folder": "" }
  },
  "graphics": { "rayTracing": true, "skipTextureLevels": 1, "readbackLinearImages": true, "asyncCompute": false, "tessellation": true, "occlusionQueries": false, "relaxedShaderFloat": false, "lastParticleCount": false },
  "advanced": {
    "asyncEarlyLabels": true, "upscaleGuard": 1, "fastImageClears": true, "narrowImageStages": true, "skipEmptySubmits": true, "loadInPlace": true, "emitterLoads": 3,
    "rayTracingEarly": true, "uniformDescriptors": true, "vectorLoads": true, "amdNativeFloats": false, "drawSpin": 100, "protectGapPages": 64, "uploadGapPages": 32
  },
  "shaders": {
    "cache": true, "list": true, "pacedCacheSave": true, "otherLists": { "seconds": 60, "background": true }, "background": true, "onDemand": true, "threads": 8, "readAhead": true,
    "pauseOnCompile": { "mode": "auto", "auto": { "waitWords": 90000, "drawWords": 90000, "sumWords": 270000, "leaveOutDraws": true, "skipNonPausing": true } }
  },
  "audio": { "output": "TV", "3d": false, "microphone": "" },
  "controller": { "lightColor": "", "vibration": 100, "speakerVolume": 50, "keyboardPlayer": 0, "keymap": { "Square": "Mouse:Left", "Pad:Square": "West", "MouseLook": "On" } },
  "trophies": { "notifications": true, "seconds": 6 },
  "cpu": { "amd": false },
  "cheats": { "menu": false },
  "log": { "output": "Silent", "file": "_kyty.txt", "performance": false },
  "arguments": [],
  "environment": {},
  "launcher": {}
}
```

## Notes

| Setting | Meaning |
| --- | --- |
| `game.folder` | Game folder, ELF or ZArchive. Not set: the folder `game`, if it or the update folder holds `eboot.bin`. |
| `game.updateFolder` | Folder with the files of an update, laid out like the game folder, also `eboot.bin` and `sce_sys/param.json`. A file there is used in place of the game folder's; all others come from the game folder. It must exist, and is looked through once at the start. Also `--update-dir <folder>`. |
| `game.patch` | Patch file. It must exist. |
| `game.skipIntro` | Skips the emulator's splash screen and the game's logos and notices. |
| `display.presentMode` | `Fifo`, `Mailbox` or `Immediate`. |
| `display.gpu` | Number of the graphics card, `-1` for automatic. |
| `display.flipsWhenReady` | A frame that came too late for one 60th of a second is shown as soon as it is ready, not at the next one. The game keeps its own 60 Hz. Also `--flips-when-ready`. |
| `display.maxFps` | Shows no more real frames per second than this, evenly spaced; generated ones come on top. Most even with `display.flipsWhenReady`: without it a frame can only be shown every 60th of a second, so only 60, 30, 20 and 15 are even. `0`: no limit. Also `KYTY_MAX_FPS`. |
| `display.reflex` | NVIDIA Reflex, for less delay between the controller and the picture: the game begins a frame, and reads the controller, only when the frame would not just wait for the card. NVIDIA's driver decides, and it only holds the game back while frames queue up in front of the card. Ghost of Yotei waits for its last frame by itself before it hands over the next one, so expect little there; a small imitation of its frame loop got neither less delay nor fewer frames. `on`, or `boost`, which also keeps the card's clocks up and takes more power. Only on NVIDIA cards whose driver has `VK_NV_low_latency2`; on others nothing changes but a warning. Works beside `upscaling.frameGeneration` of both kinds. `display.maxFps` still holds back finished pictures, so its delay stays. Not measured in the game yet. `off` by default; also `--reflex`. The F2 panel then has the time from the controller read to the present of the frame, and the log ends with it (`FRAME_LATENCY`). `log.performance` measures the same with `off`. |
| `cheats.menu` | A cheat menu in the game: `Home` or the PlayStation button opens it. Only for PPSA26344 02.002.000. `false` by default. Also `KYTY_CHEAT_MENU`. |
| `upscaling.dlss` | Runs DLSS in place of the game's FSR3. `preset`: a letter from `A` to `O`. |
| `upscaling.dlss.folder` | Folder with `nvngx_dlss.dll`. Not set: `dlss`, then the folder of `config.json`, then `dlss` next to the program. |
| `upscaling.fsr.enabled` | Runs FSR 4 from AMD's library in place of the game's FSR3. Only with an AMD card; with any other the emulator prints a warning and the game's FSR3 runs, as it does when the library's `amd_fidelityfx_upscaler_vk.dll` is missing or fails. With `upscaling.dlss.enabled` on as well, this one does nothing. Frame generation works beside it. Tested only by iko14 on an RX 7900 XT. Off by default; also `KYTY_FSR4=1`. |
| `upscaling.fsr.model` | The model of FSR 4. `int8-lite`: the fastest, and the launcher's. `int8` and `int8-rdna2`: larger and slower. `fp8`: only where the driver supports 8-bit floats. Not set: the library's choice for the card. The library has no setting for this: a named model answers in the library's place, in memory, only when the library itself says the card supports it; otherwise FSR 4 is turned off with a warning and the game's FSR3 runs. `fsr3`: the library's FSR 3.1 instead, on every card. Also `KYTY_FSR_MODEL`. |
| `upscaling.fsr.folder` | Folder with `amd_fidelityfx_loader_vk.dll`. Not set: `fsr`, then the folder of `config.json`, then `fsr` next to the program. |
| `upscaling.frameGeneration.method` | `fsr`: AMD's frame generation, on every card. `dlss`: NVIDIA's, only on a GeForce RTX 40 or 50 with the files of `upscaling.streamline.folder`, and "Hardware-accelerated GPU scheduling" turned on in Windows. Where it cannot start, the emulator prints the reason and `fsr` runs. Not tested yet. `kyty_emulator --frame-generation-check` tells whether this PC can do it. Also `--frame-generation-method`. |
| `upscaling.frameGeneration.multiplier` | Only for `dlss`: frames shown for each real one, `2` to `4`. More than `2` needs an RTX 50. With `dlss`, NVIDIA's library spaces the frames and `Fifo` becomes `Immediate`; `display.maxFps` still limits the real ones. |
| `upscaling.frameGeneration.maxPercent` | Only for `fsr`: at most this many generated frames for 100 real ones. |
| `upscaling.streamline.folder` | Folder with these files of NVIDIA Streamline 2.14.16: `sl.interposer.dll`, `sl.common.dll`, `sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`, `nvngx_dlssg.dll`, and for DLSS beside it `sl.dlss.dll`. They are in `bin\x64` of `streamline-sdk-v2.14.16.zip` at https://github.com/NVIDIA-RTX/Streamline/releases; the launcher downloads them. Not set: `streamline`, then the folder of `config.json`, then `streamline` next to the program. |
| `upscaling.frameGeneration.overlayPercent` | The game draws dark rims and tints over the finished scene. If such an even layer hides at most this much of the scene, it moves along in generated frames; otherwise it is held still like the UI, and the scene under it shows double. `0`: always held still. Default `50`. |
| `graphics.lastParticleCount` | Only Ghost of Yotei 1.512 and 2.002. The game reads how many particles are alive in each effect and waits for the graphics card to know. `true` gives it the last finished count plus what was added since, so it does not wait; some effects still make it wait. Particles then stop or start again a few frames late. Off by default; also `KYTY_LAST_PARTICLE_COUNT=1`, and `2` waits as usual and compares the counts in the performance log. |
| `graphics.asyncCompute` | Runs the cloth work of Ghost of Yotei on a separate queue of the card, beside the picture. Off by default; also `KYTY_ASYNC_COMPUTE=1`. The V2 GPU backend does not read it: there it is `gpuBackend.asyncCompute`, on by default. |
| `advanced` | Fine tuning of the emulator. The values above are the built-in ones and right for most; change them to look for a fault or to compare speed. |
| `advanced.asyncEarlyLabels` | Only with `graphics.asyncCompute`: lets the card wait for the separate queue, instead of the emulator. |
| `advanced.upscaleGuard` | Replaces broken numbers in what DLSS, FSR and frame generation are given; they can turn the scene black. `0`: off. `1`: in the motion vectors, once per frame. `2`: also in colour and exposure, slower. |
| `advanced.fastImageClears` | Clears images of the format R16G16 SNORM directly instead of loading them. |
| `advanced.narrowImageStages` | Lets the card wait for fewer stages between passes. `false`: the older, wider waits. |
| `advanced.skipEmptySubmits` | Sends no empty command lists to the card. |
| `advanced.loadInPlace` | Reads what only the processor wrote without waiting for the card. |
| `advanced.emitterLoads` | The same for the particle emitters of Ghost of Yotei 1.512. `0`: off, `1`: only the proven places, `3`: all. |
| `advanced.rayTracingEarly` | Treats ray tracing geometry as still again once it has not changed for a while. |
| `advanced.uniformDescriptors`, `advanced.vectorLoads` | Shorter shader code. A change builds shaders anew. |
| `advanced.amdNativeFloats` | AMD cards only: 16-bit maths in shaders run natively, and the card flushes tiny 32-bit values itself. Off, as no AMD card has run it yet. A change builds shaders anew. |
| `advanced.drawSpin` | Microseconds a helper thread stays awake for the next draw, up to 100000. |
| `advanced.protectGapPages`, `advanced.uploadGapPages` | Memory pages between two changed places up to which both are handled in one step: when pages are protected again (`0`: no limit), and when data goes to the card. |
| `gpuBackend.readSites` | `1` notes which loads in the game's code wait for data of the graphics card, how long, and which shaders wrote it. The table goes to `_PipelineCache/<title>_<version>.reads.txt` and to the log when the emulator is closed; a crash loses it. It holds places and names of instructions, no code. Needs no `log.performance`. Off by default; also `--gpu-read-sites 1`. |
| `shaders.threads` | Threads that build shaders. `0`: 4, or one less than the processor has if that is fewer. |
| `shaders.pacedCacheSave` | While the game runs, the graphics driver's cache goes to the disk every ten minutes in small pieces with pauses, so that a slow SSD can still read for the game meanwhile. `false`: all at once, which is quicker and fine on a fast SSD. At the end it is always written at once. Also `KYTY_PACED_CACHE_SAVE`. |
| `shaders.otherLists` | Shader lists of other players: put them into `_PipelineCache` with the title and version in the name, such as `friend-PPSA26344.v1.shaderlist`, `friend-PPSA26344.v1.wave32.shaderlist` or `friend-PPSA26344.v1.wave64.shaderlist`. Each PC writes its own list with its compute lane width (`<title>.v1.wave32.shaderlist` on 32-lane cards, `<title>.v1.wave64.shaderlist` on 64-lane cards); legacy `<title>.v1.shaderlist` files and lists from the other lane width are picked up automatically and have their compute and mesh subgroup sizes adapted to match this GPU. A start builds the shaders and pipelines that only they have, so that the game does not stop for them later: for up to `seconds` (`0`: off), the last ones of each list first, and of each shader only its last variant. Then the game starts in any case. With `background` (and `shaders.background`) the rest is built while you play, one or two at a time and only with enough free memory; the next starts go on. What three sessions of some minutes did not get done is left to the game (`<title>.shaders.others_tried`; delete it to try again). Your own list and those files stay as they are; your own gets a shader once the game uses it. Needs `shaders.cache` and `shaders.list`. |
| `shaders.background` | An update of the emulator can change how shaders are built. The game then starts with the stored ones, and new ones are built at low priority while you play; the next start uses them. Needs `shaders.cache` and `shaders.list`. `false`: the stored ones stay as they are. On by default; also `KYTY_BACKGROUND_SHADERS=0` or `--no-background-shaders`. To build everything anew before the game starts, delete the `.shaders` files in `_PipelineCache`, but keep the `.shaderlist`. The work stops when the `.bin` file there comes near its size limit (3.5 GiB, or `KYTY_DRIVER_CACHE_COMPACT_MB`); the log says so. Keep the folder `GLCache` beside it: with it a start makes a `.bin` that has grown to twice its size (and over 1 GiB) anew in seconds, without it only at the limit, which takes many minutes. Do not run older versions of the emulator on the same folder: they throw most of the stored shaders away. |
| `shaders.onDemand` | A start loads the shader pipelines that the last four sessions used, and the game loads any other from `_PipelineCache` when it needs it, which takes a few milliseconds at most. `false` loads all at the start, which takes several GB of memory. Needs `shaders.cache`. On by default; also `KYTY_PIPELINES_ON_DEMAND=0` or `--no-pipelines-on-demand`. The file `.shaders.used` there names what was used; it can be deleted, and the next start then checks every pipeline. |
| `shaders.halvesInTurn` | Compute shaders for 64 lanes run natively at 64 lanes on GPUs that support 64-lane compute subgroups (detected automatically), and as two 32-lane halves in one thread on 32-lane GPUs. On 32-lane GPUs with `true`, long stretches of their code are in the shader once, in a loop over the halves, instead of twice. The driver compiles large ones about a third faster and with less memory; the results are the same. Only shaders that are not stored yet are made this way; stored ones stay as they are. Default `true`. |
| `shaders.pauseOnCompile.mode` | `auto` holds the game only for large shaders, `always` for all, `never` for none. |
| `shaders.pauseOnCompile.auto` | Sizes in SPIR-V words above which `auto` holds the game: for a shader the game waits for (`waitWords`), for a draw (`drawWords`), and for everything being built (`sumWords`). `leaveOutDraws` leaves small draws out until their shader is there. `skipNonPausing` does so for more of the draws, those whose shader is too small to pause for (up to `waitWords`). |
| `audio.output` | `TV`, `AVReceiver`, `SoundBar` or `Headphones`. |
| `controller.lightColor` | `#RRGGBB`. Not set: the game chooses. |
| `controller.keymap` | Same names as `--keymap`. `PadLayer`: `On` or `Off` puts the small touchpad and the tilt on the `GyroToggle` button of every gamepad or of none; not set: those without a touchpad. |
| `log.output` | `Silent`, `Console` or `File`. |
| `log.performance` | Prints performance statistics. |
| `arguments` | Any other command line option, one list entry per word: `["--gpu-assisted-validation"]`. |
| `environment` | Any other `KYTY_` variable: `{ "KYTY_GPU_PROFILE": "1" }`. |
| `launcher` | Only for the launcher; the emulator skips it. |

If DLSS, FSR 4 or frame generation is on but its DLL is missing, the emulator prints a warning and runs without it.

## Default keyboard and mouse controls

**Tsushima PC** is the default in the launcher’s Controls page for Ghost of Yōtei `02.002.000`. It uses the shipped Ghost of Tsushima PC defaults where the games share an action. The handful of Yōtei-specific mappings are marked in the table. [Input research and Tsushima’s full default table](https://github.com/alielmorsy/yotei-port/discussions/108#discussioncomment-21021217)

Edit a binding or select another layout in the launcher to use your own controls. In `config.json`, `controller.pcKeys` selects the Tsushima layout when `true`, and `controller.keymap` supplies the custom bindings when it is `false`. A standalone emulator with no keyboard mappings defaults to Tsushima PC on the supported game version. Keyboard, mouse and controller all work at the same time, and the game shows the keys or buttons of whichever you used last. `"MouseLook": "Off"` keeps the mouse off the camera, but only with your own bindings.

Press `Page Up` for a faster mouse camera or `Page Down` for a slower one while you play. Hold the key to keep going. The speed appears on screen, and is written to `controller.keymap.MouseSensitivity` (`0.1` to `5`) for the next start, in a new `config.json` if there is none. A binding of your own on either key goes first.

Keys below are physical positions on a US keyboard. The game shows the local key name or keycap. On a keyboard without Latin letters, such as a Russian one, it shows the US letter of the key, because the game’s font and the keycaps have no others. The game’s choice of controller scheme and stick settings do not change the PC layout.

| Input | In play | In menus |
|---|---|---|
| `W` `A` `S` `D`, arrows | Move with WASD | Navigate; on the map, WASD moves freely and the arrows go from one place to the next |
| Mouse movement | Turn the game camera | Move the cursor |
| Wheel | | Navigate up or down |
| Left click | Light attack, fire while aiming | Confirm the item under the cursor |
| Right click | Heavy attack, next ammo type while aiming | Hold and drag to pan the map or rotate the model |
| Middle click | Target lock or spyglass (Yōtei’s use of the Focused Hearing slot) | |
| `Space`, `Enter` | `Space` jumps | Confirm |
| `Left Alt` | Dodge | |
| `Esc`, `Backspace` | `Esc` opens the game’s menu, or closes what the game shows, as a note or a camp | Back |
| `Shift` | Sprint | |
| `Ctrl` | Aim | L2 |
| `Q` | Block or parry, change aiming side while aiming | L1 |
| `E` | Interact | R1 |
| `T`, mouse side button 1 | Hold for the weapon or stance wheel | |
| `F` | Use quickfire weapon | Square, R1 in Settings |
| `R`, mouse side button 2 | Hold to select quickfire weapon | `R` is Triangle |
| `1`–`4` | Choose Stone, Water, Wind, Moon on the stance wheel, or a quick answer when the game asks | `3` is Circle, `4` is Cross |
| `1`–`5` | Choose a weapon or quickfire slot while its wheel is open (Yōtei adds slot five) | |
| `C` | Crouch or concentrate | R2 |
| `V` | Special ability | R3 |
| `X` | Standoff | Touchpad click |
| `Z` | Heal | L3 |
| `H`, `P` | Call horse, photo mode | |
| `G`, `Y`, `5`, `6` | Guiding Wind, shamisen, draw or stow weapon, bow | |
| `Tab`, `M` | Open the map, or view what the game has just shown | `M` opens the map |
| `B` | Toggle mouse drawing for Yōtei’s continuous touch gestures | |

Guiding Wind, shamisen, draw or stow, and bow have dedicated keys. Each key supplies the corresponding gesture to the game. For continuous touch, the mouse takes over when an interaction, such as painting, has waited for a finger for half a second. It stays with the camera while you fight, aim, ride or dodge. Hold the left mouse button to draw and press the on-screen `B` shortcut to return to the camera. The game can request drawing again on the next interaction.

Game menus show the pointer, and a click confirms the item under it. The game’s menus know no pointer, so the emulator reads from the game where the texts of a menu are and which one is lit, moves the highlight to the one under the pointer with the direction buttons, and then confirms. That takes a moment for each step. A click on a page name at the top opens that page, and a click on a hint such as “Esc Exit” presses its button. On the map a click confirms at the map’s own cursor. A click where there is nothing does nothing. Where the texts do not tell, it watches the picture instead. If the highlight does not get there, nothing is confirmed; a second click within two seconds confirms what is highlighted. A double click counts as one click. Hold the button for items that want to be held. The wheel and the navigation keys move the highlight as well, and any key ends the search. The environment variable `KYTY_MENU_CLICK=0` makes every click confirm the highlighted item at once.

The emulator’s close-game menu also supports selecting an item by pointing at it.

The keycap art comes from [mertokert’s PR #86](https://github.com/alielmorsy/yotei-port/pull/86), with assets by andrew-bc. Known game prompt textures switch with the input device. The pictures in Settings show the keys used in play, because its Controls page lists the play actions. Prompts whose keycap is unavailable use a key name or keep the game’s original symbol.
