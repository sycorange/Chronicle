# PS Vita port, Phase 1

This folder builds Chronicle for a PS Vita running HENkaku/Ensō. Phase 1 has **no renderer**: the screen
stays black while the game boots, loads its data and runs. The point is to measure how much memory the
game needs on the Vita before writing a graphics backend (Phase 2, vitaGL).

## What changed for the Vita

- `port/vita/`: the entry point (`src/main.cpp`), arena memory without page guards (`src/memory.cpp`), a
  renderer that draws nothing (`src/gfx_null.cpp`), stubs, LiveArea art and `vita.cmake`.
- `port/include/game/types.h`: a 16-byte `u_long128` struct where the compiler has no `__int128`.
- `port/include/port.h`: the PS2's 64-bit `u_long` on the Vita's 32-bit `long`, as on Windows, and
  `DC_CONSOLE` for behaviour the Switch and Vita share.
- Kazarov (`tools/kazarov`): no Vulkan or shaders on `VITA`, and the 4 GiB pointer checks skipped on
  32-bit hosts, where no pointer is ever truncated.

## Build (Linux or WSL)

1. Install VitaSDK with every package (this includes SDL3):

   ```sh
   sudo apt install make git cmake ninja-build python3 curl bzip2 xz-utils patch
   export VITASDK=/usr/local/vitasdk PATH=/usr/local/vitasdk/bin:$PATH
   git clone https://github.com/vitasdk/vdpm && cd vdpm
   ./bootstrap-vitasdk.sh && ./install-all.sh
   ```

2. From the checkout: `port/vita/build.sh`. The result is `port/build/vita/darkcloud.vpk`.

## Install and run

1. On a PC, extract and pack your disc: `dcdata extract "Dark Cloud (NTSC).iso" data` then
   `dcdata pack data` (writes `data.zip`).
2. Copy `data.zip` to `ux0:data/chronicle/` on the Vita (VitaShell, SELECT for USB).
3. Install `darkcloud.vpk` with VitaShell and start **Chronicle** from the LiveArea.
4. Let it run for a minute, then close it with the PS button.
5. Read `ux0:data/chronicle/log.txt` and `memlog.txt`.

`args.txt` in `ux0:data/chronicle/` adds command-line words, one or more per line;
`--env NAME=VALUE` sets an environment variable.
