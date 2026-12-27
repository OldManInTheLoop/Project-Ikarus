#!/bin/bash
# Run only after board handoff. Both modes use identical workload and device.
set -euo pipefail
root=$(realpath "${1:?archive directory}")
gguf=$(realpath "${2:?first GGUF shard}")
out=${3:?new output directory}
gt=/sys/class/drm/card1/device/tile0/gt0
test "$(cat /sys/class/drm/card1/device/device)" = 0xe223
test -r "$gguf"
mkdir "$out"
cd "$out"
for exe in kv_wide kv_index_check; do
    for trial in fp32-a fp16-a fp16-b fp32-b; do
        mode=${trial%-*}
        dir="$exe-$trial"
        mkdir "$dir"
        binary="$root/$mode/target/release/examples/$exe"
        for retry in {1..60}; do
            state=$(cat "$gt/gtidle/idle_status")
            mhz=$(cat "$gt/freq0/act_freq")
            if [[ $state == gt-c6 && $mhz == 0 ]]; then break; fi
            sleep 0.5
        done
        echo "$(date -Iseconds) $dir $state $mhz MHz"
        [[ $state == gt-c6 && $mhz == 0 ]] || exit 3
        (cd "$dir"; sha256sum "$binary"; "$binary" "$gguf") 2>&1 | tee "$dir/run.log"
    done
done
