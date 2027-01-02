# Ghost of Yōtei on PC (KytyPS5 fork)

> [!IMPORTANT]
> This is still very early in development, and contributing is very welcome. From 0.6.0 on, only version 02.002.000 of the game is supported. Thanks for your patience!
> 
Ghost of Yōtei PC port, written on top of KytyPS5 with custom patches.

**[Join the Discord](https://discord.gg/YFV6MTaXEX)** for setup help, bug reports and testing.

> [!IMPORTANT]
> Unofficial fan project, not affiliated with Sony Interactive Entertainment, Sucker Punch Productions or PlayStation. This is an emulator, not the game: you need your own legally obtained copy (PPSA26344, version 02.002.000). See the [legal notice](#legal-notice).
>
> As this is getting more popular: please do not ask me where to find dumps or to send you files. Use your own dump, at your own risk.

## Status

Work in progress, but playable. Tested on one PC: RTX 3070 Ti 8 GB, Ryzen 7 5700X3D, 32 GB RAM, Quality mode, rendered at 1792x1008, output 2560x1440, with ray tracing and DLSS.

>[!info]
> Looking for people to translate launcher for different languages 

- Calm scenes: about 28 to 40 FPS
- Busy scenes and fights: about 17 to 24 FPS
- The first start and new areas stop or hitch while new shaders are built. They are kept, so it gets better the more you play.
- Visuals are soo clear at the moment

These are real frames, without generated ones, from our own play sessions. Your numbers will differ.

FSR 4 needs an AMD card and was tested by one player only, iko14. With an AMD card the launcher sets up what he played on his PC (RX 7900 XT 20 GB, Ryzen 7 9800X3D, 32 GB RAM), at the first start and with "Suggest for this PC". It aims for at least 30 FPS and prefers a good picture over more frames:
- Output 3840x2160, rendered at 2560x1440 with FSR 4 Lite, full detail, ray tracing, no generated frames, even frame times. At one place in the field it held an even 34 FPS on a 240 Hz screen. Long sessions and fights are not measured.
- On screens below 200 Hz the limit is 30 FPS. AMD cards slower than an RX 7900 or RX 9070 render at 1920x1080 for a 4K picture. Both are estimates, not tests.

## Features

**Picture**
- DLSS in place of the game's FSR 3 (`--fsr3-to-dlss`)
- FSR 4 in place of the game's FSR 3 (`upscaling.fsr.enabled`), only with an AMD card. The launcher chooses it there by itself, with the lite model. Without it, or when it fails, the game's own FSR 3 runs, as on every other card
- Even frame times (`display.flipsWhenReady` with `display.maxFps`), a switch in the launcher and on by itself with an AMD card
- NVIDIA Reflex (`display.reflex`), off by default and not measured yet
- Ray tracing on the GPU's own hardware (`--native-rt`)
- Frame generation with AMD FidelityFX (`--frame-generation`)
- Frame generation with NVIDIA DLSS on a GeForce RTX 40 or 50 (`--frame-generation-method dlss`), with files that you get from NVIDIA, see `upscaling.streamline.folder` in [docs/config.md](docs/config.md). Not tested yet
- Patches for the resolution and the 30 FPS cap of the Quality mode, see [game_patches](game_patches/README.md)
- Shadow maps and stencil buffers that the game clears or writes in unusual ways are handled

**Shaders**
- Shaders, pipelines and the driver's cache are kept between starts (`--shader-cache`)
- A list of every shader met, which rebuilds missing ones before the game starts (`--shader-list`), named by the GPU's compute lane width (`wave32` or `wave64`) and automatically adapted across 32-lane and 64-lane GPUs
- Automatic 64-lane compute path on GPUs that support native 64-lane subgroups, falling back to two 32-lane halves on 32-lane GPUs
- An automatic pause that holds the game only for large shaders (`--auto-pause-on-compile`)

**Speed**
- Vulkan commands are recorded and submitted on a thread of their own, and other threads prepare draws and dispatches ahead
- Compute work such as cloth can run on a separate queue of the card (`KYTY_ASYNC_COMPUTE=1`)
- The card reads many values itself that the CPU used to wait for
- The game's copies, command packets and bone matrices are written without an exception for each protected page
- The finest level of large compressed textures is left out to save video memory (`--skip-texture-levels 0` turns this off)



## Running it

1. Download the zip from the [releases](https://github.com/alielmorsy/yotei-port/releases) and unpack it into a folder of its own.
2. Start `YoteiLauncher.exe`. Put your own legal game into the empty `game` folder beside it, or choose the folder where you have it.
3. With an NVIDIA RTX card, get DLSS with the button on the launcher's Versions page. It comes from NVIDIA and is not part of the zip. FSR 4 for AMD cards is in the zip.
4. Press Play.

Everything stays in that one folder:

| Name | What it is |
|---|---|
| `YoteiLauncher.exe` | The launcher. It also finds new versions and can install older ones. |
| `kyty_emulator.exe` | The emulator. It can be started without the launcher and uses the same settings. |
| `config.json` | All settings, including the [default Tsushima PC controls](docs/config.md#default-keyboard-and-mouse-controls) |
| `game` | Your game |
| `game_patches` | Extra patches, see [game_patches](game_patches/README.md) |
| `fsr`, `dlss` | AMD's and NVIDIA's libraries |
| `versions` | Other versions of the emulator |
| `_SaveData`, `_PipelineCache` | Your saves; compiled shaders and the list of shaders. All versions share them. |

On the launcher’s **Saves** tab, choose **Import from PS5** to import a decrypted GarlicSaves ZIP. See the [save importer guide](tools/save-import/README.md) for supported exports and backup recovery.



Keys: `F2` shows or hides the overlay, `Shift+F2` its details. `F8` changes which player the keyboard controls, `Page Up` and `Page Down` make the mouse camera faster or slower. In Ghost of Yōtei 2.002, [keyboard and mouse](docs/config.md#default-keyboard-and-mouse-controls) always work beside a controller, and the game shows the buttons of whichever you used last.


## Building

Windows, 64 bit. You need:

- Visual Studio 2022 or its Build Tools with **Desktop development with C++**
- LLVM with `clang-cl` (`cl.exe` is not supported), CMake and Ninja
- `glslang` in the `PATH`, for example with `vcpkg install "glslang[tools,opt]:x64-windows"`

In an **x64 Native Tools Command Prompt for VS 2022**:

```bat
git clone --recursive https://github.com/alielmorsy/yotei-port.git
cd yotei-port
cmake -S . -B _Build/windows -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl -DKYTY_BUILD_LAUNCHER=OFF -DKYTY_ENABLE_LTO=ON
cmake --build _Build/windows --parallel --target kyty_emulator
cmake --install _Build/windows --prefix _Build/package
```

The emulator is in `_Build/package`.

The launcher is a C# program in `yotei_launcher` with targets of its own. It needs the .NET SDK 8 or newer:

```bat
cmake --build _Build/windows --target yotei_launcher
cmake --build _Build/windows --target run_yotei_launcher
```

The first builds it next to `kyty_emulator.exe`, the second builds both and starts it. In Git Bash, `tools/package.sh _Build/windows <new folder>` makes the complete folder and the zip.

## Contributors

Thank you to everyone who made this port better:

<a href="https://github.com/rix1337" title="rix1337"><img src="https://github.com/rix1337.png?size=128" width="64" height="64" alt="rix1337"></a>
<a href="https://github.com/iko14" title="iko14"><img src="https://github.com/iko14.png?size=128" width="64" height="64" alt="iko14"></a>
<a href="https://github.com/WonderingViper" title="WonderingViper"><img src="https://github.com/WonderingViper.png?size=128" width="64" height="64" alt="WonderingViper"></a>
<a href="https://github.com/havocrrr" title="havocrrr"><img src="https://github.com/havocrrr.png?size=128" width="64" height="64" alt="havocrrr"></a>
<a href="https://github.com/GenePoz" title="GenePoz"><img src="https://github.com/GenePoz.png?size=128" width="64" height="64" alt="GenePoz"></a>
<a href="https://github.com/guoqingzeng9610-eng" title="guoqingzeng9610-eng"><img src="https://github.com/guoqingzeng9610-eng.png?size=128" width="64" height="64" alt="guoqingzeng9610-eng"></a>
<a href="https://github.com/selebate" title="selebate"><img src="https://github.com/selebate.png?size=128" width="64" height="64" alt="selebate"></a>
<a href="https://github.com/SAM33D" title="SAM33D"><img src="https://github.com/SAM33D.png?size=128" width="64" height="64" alt="SAM33D"></a>
<a href="https://github.com/burdukowsky" title="burdukowsky"><img src="https://github.com/burdukowsky.png?size=128" width="64" height="64" alt="burdukowsky"></a>
<a href="https://github.com/Jackich2" title="Jackich2"><img src="https://github.com/Jackich2.png?size=128" width="64" height="64" alt="Jackich2"></a>
<a href="https://github.com/mertokert" title="mertokert"><img src="https://github.com/mertokert.png?size=128" width="64" height="64" alt="mertokert"></a>
<a href="https://github.com/pomazanbohdan" title="pomazanbohdan"><img src="https://github.com/pomazanbohdan.png?size=128" width="64" height="64" alt="pomazanbohdan"></a>
<a href="https://github.com/tomchali" title="tomchali"><img src="https://github.com/tomchali.png?size=128" width="64" height="64" alt="tomchali"></a>
<a href="https://github.com/IDerr" title="IDerr"><img src="https://github.com/IDerr.png?size=128" width="64" height="64" alt="IDerr"></a>

## Legal notice

- This is an unofficial fan project. It is not affiliated with, endorsed by or sponsored by Sony Interactive Entertainment, Sucker Punch Productions or PlayStation.
- Names and trademarks belong to their owners. They are used only to say what the software works with.
- This is an emulator, not the game. A copy of the game is not included, and the project does not link to one or help to find one.
- You need your own legally obtained copy, and you have to follow the law of your country.
- No support for piracy. Issues that ask for game files, keys or download links are closed.
- Open source under [GPL-2.0](LICENSE), based on KytyPS5 and Kyty (see [Credits and license](#credits-and-license)).
- Provided as is, without warranty.

## Credits and license

[GPL-2.0](LICENSE), like KytyPS5. Based on [KytyPS5](https://github.com/KytyPS5/KytyPS5) and [Kyty](https://github.com/InoriRus/Kyty).

- [Erlou93/KytyPS5-Yotei](https://github.com/Erlou93/KytyPS5-Yotei) (Erlou): the command recorder and the resolution and performance patches.
- [KytyPS5-GTA](https://github.com/simnJS/KytyPS5-GTA) (TheCruZ and contributors): `rangeSet.h`.
- Ideas and findings from AnyKyty (Jan Slegl, Simon), AnyPS5 (TheBlenDed, Simon), Jetsku/KytyPS5 and others. The commit messages and source comments name them in each place.

## Display and in-game overlay contributions

[rix1337](https://github.com/rix1337) contributed the overlay typography and UI,
hold-to-quit confirmation, Windows app icon, startup defaults, and automatic
ultrawide selection. The ultrawide patch builds on resolution and rendering
values from [Erlou’s KytyPS5-Yotei](https://github.com/Erlou93/KytyPS5-Yotei).

[rix1337](https://github.com/rix1337) also designed the launcher’s refreshed UI, including its typography, palette, and brush-stroke controls.
