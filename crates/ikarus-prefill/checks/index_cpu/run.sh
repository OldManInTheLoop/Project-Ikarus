#!/bin/bash
# Prüft die neue Gruppenwahl ohne Karte. Braucht g++ ab 14 und OpenCL für den Prozessor. KERNELS: anderer Ordner für esimd_index.cpp.
set -e
cd "$(dirname "$0")"; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
g++ -std=c++23 -O2 -march=native -w -I../direct_cpu -I../dense_rows_cpu -I"${KERNELS:-../../kernels}" ${ASAN:+-fsanitize=address} main.cpp -o "$t/a" -lpthread -l:libOpenCL.so.1
nice "$t/a"
