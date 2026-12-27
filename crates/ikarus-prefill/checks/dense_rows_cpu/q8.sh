#!/bin/bash
# Prüft die Q8_0-Zeilenkernel ohne Karte. Braucht nur g++ ab 14.
set -e
cd "$(dirname "$0")"; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
g++ -std=c++23 -O1 -w -fsanitize=address -I. -I../../kernels -include atomic q8.cpp -o "$t/a" -lpthread
"$t/a"
