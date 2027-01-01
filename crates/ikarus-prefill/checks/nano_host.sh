#!/usr/bin/env bash
# Einlesekernel für down der Nano-Experten auf der CPU prüfen, ohne Karte. Aufruf: nano_host.sh ZEILEN SPALTEN, siehe nano_host/main.cpp.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
sed '/^struct ik_nano_up/,$d; /^#include/d' "$here/../kernels/esimd_nano.cpp" > "$tmp/tile.inc"
g++ -std=c++20 -O2 -march=native -fexcess-precision=16 -Wno-unknown-pragmas -I"$here/nano_host" -I"$tmp" "$here/nano_host/main.cpp" -o "$tmp/main"
"$tmp/main" "$1" "$2"
