#!/usr/bin/env bash
# Builds port/build/vita/darkcloud.vpk with VitaSDK (Linux or WSL).
#
#   export VITASDK=/usr/local/vitasdk PATH=$VITASDK/bin:$PATH
#   port/vita/build.sh
#
# VitaSDK must have SDL3 (vdpm's install-all.sh installs it). The first configure fetches
# nlohmann_json, fastgltf and simdjson from GitHub.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
: "${VITASDK:?set VITASDK to your VitaSDK install, e.g. /usr/local/vitasdk}"
build="$root/port/build/vita"
[ "${CLEAN:-0}" = 1 ] && rm -rf "$build"
cmake -S "$root" -B "$build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$VITASDK/share/vita.toolchain.cmake" \
    -DPLATFORM=VITA -DCMAKE_BUILD_TYPE=Release -DDC_BUILD_TESTS=OFF \
    -DKZ_PORT_BUILD_TIM2=ON
cmake --build "$build" --target darkcloud.vpk-vpk -j "${JOBS:-$(nproc)}"
echo "built $build/port/darkcloud.vpk"
