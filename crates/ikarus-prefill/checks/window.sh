#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 checks/idle.py
trap 'sleep 2; python3 checks/idle.py || { sleep 2; python3 checks/idle.py || { echo "B70 end state needs review"; exit 2; }; }' EXIT
"$@"
