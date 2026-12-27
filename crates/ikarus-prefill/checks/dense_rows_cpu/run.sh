#!/bin/bash
# Übersetzt und startet die CPU-Prüfung der dichten Zeilenkernel. Braucht nur g++ ab 14.
set -e
cd "$(dirname "$0")"; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
g++ -std=c++23 -O1 -w -fsanitize=address -I. -I../../kernels main.cpp -o "$t/a" -lpthread
"$t/a"
