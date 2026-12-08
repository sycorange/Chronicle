<div align="center">

# Dark Cloud for PS Vita

**A native PS Vita port of _Dark Cloud_, built on the [Chronicle](https://github.com/TheMoonPeople/Chronicle) decompilation.**

[**Download stable (v120.1)**](https://github.com/sycorange/Chronicle/releases/tag/vita-rc2) · [Download beta (v173)](https://github.com/sycorange/Chronicle/releases/tag/vita-beta1) · [All releases](https://github.com/sycorange/Chronicle/releases)

</div>

This is not an emulator: the game's own code, recovered by the Chronicle project, is compiled for the Vita and drawn with its GPU. **No game data is included.** You need your own copy of Dark Cloud (USA, SCUS-97111).

The port was written by sycorange working with Claude (Anthropic's AI model) and is tested on a PCH-2000 (firmware 3.65, HENkaku Ensō).

## Which build should I pick?

| Build | Who it's for |
|---|---|
| **Stable (v120.1)** | Most players. The release candidate plus a fix for the crash when recruiting Goro in Matataki. |
| **Beta (v173)** | Newer and faster: better performance in towns and dungeons, unlocked frame rate, a much faster weapon menu, fewer menu hitches. Less tested. |

Both install over an older version; your data and saves stay as they are.

## What you need

- A PS Vita or PS TV with HENkaku/Ensō and about 6 GB free on `ux0:`.
- `libshacccg.suprx` in `ur0:data/` (extract it with ShaRKBR33D). Without it the screen stays black.
- A Dark Cloud (USA) disc image made from your own disc.

## Install (Windows)

1. From [release candidate 1](https://github.com/sycorange/Chronicle/releases/tag/vita-rc1), download `chronicle-vita-setup-windows-v2.zip` and unzip it.
2. Drag your disc image onto `Make data.zip - drag your disc image onto this file.bat`. It needs about 12 GB free and takes several minutes.
3. Copy the `chronicle` folder from `copy-to-vita` to `ux0:data/` on the Vita (VitaShell, SELECT for USB).
4. Install the stable or beta `.vpk` with VitaShell and start Chronicle from the home screen.

Other systems: see the release candidate 1 notes.

## Controls and settings

The buttons are the PS2's. The right stick turns the camera; the top half of the rear touchpad is L2 (left) and R2 (right).

| Buttons | Setting |
|---|---|
| L + R + Left | Shadows (off by default) |
| L + R + Right | Wide (16:9) or 4:3 picture |
| L + R + Up | Performance mode (on by default) |
| L + R + Down | Frame rate: unlocked (beta default), 60 where possible, or 30 |
| L + R + Select | Screenshot to `ux0:data/chronicle/` |

## Reporting a crash

Please open an issue with:

- which build you were on (stable v120.1 or beta v173),
- the `.psp2dmp` file from `ux0:data/` made at the crash,
- `ux0:data/chronicle/log.txt`,
- and, if you can, your save from just before it.

## Source and credits

- The Vita port's code is on the [`vita`](https://github.com/sycorange/Chronicle/tree/vita) branch.
- Everything rests on [Chronicle](https://github.com/TheMoonPeople/Chronicle) and [Kazarov](https://github.com/TheMoonPeople/Kazarov) by TheMoonPeople and contributors: the decompilation, the modern port and the data tools. Their README, with the decompilation's progress and the PC, macOS and Switch builds, is [here](https://github.com/TheMoonPeople/Chronicle#readme). Join them on [Discord](https://discord.gg/RGuE998sDY).
- Dark Cloud is © Sony Interactive Entertainment / Level-5. This project contains no game assets.
