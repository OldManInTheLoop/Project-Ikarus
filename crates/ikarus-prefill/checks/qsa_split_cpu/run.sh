#!/bin/bash
# Prüft die Decode-Attention in ESIMD ohne Karte. Braucht nur g++ ab 14.
set -e
cd "$(dirname "$0")"; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
g++ -std=c++23 -O2 -w -fsanitize=address -I../direct_cpu -I../dense_rows_cpu -I../../kernels main.cpp -o "$t/a" -lpthread
p=(); for n in 4 6; do "$t/a" $n & p+=($!); done; for i in "${p[@]}"; do wait $i; done
