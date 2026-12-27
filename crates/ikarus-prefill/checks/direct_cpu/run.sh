#!/bin/bash
# Übersetzt und startet die CPU-Prüfung von esimd_direct.cpp. Braucht nur g++ ab 14.
set -e
cd "$(dirname "$0")"; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
g++ -std=c++23 -O2 -w -I. -I../dense_rows_cpu -I../../kernels main.cpp -o "$t/a" -lpthread
"$t/a"
