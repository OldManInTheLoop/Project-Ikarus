#!/bin/bash
# Build two isolated snapshots; the measured GPU cache code is not shipped on main.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
root=${1:?new absolute build path}
mkdir "$root"
git diff a382bc3d21b525bd030097c54bca3a5b2e3ee0c2 4cd51befcf5b06cad6ee8a6978da11deb47f0aff -- \
 crates/ikarus-engine/src/engine/resident.rs crates/ikarus-engine/src/engine/resident/ \
 crates/ikarus-prefill/kernels/xmx.cl >"$root/cache.patch"
for mode in fp16 fp32; do
    base=3c4b5d8
    if [[ $mode == fp32 ]]; then base=38499f5; fi
    dir="$root/$mode"
    mkdir "$dir"
    git archive "$base" | tar -x -C "$dir"
    git show 3c4b5d8:crates/ikarus-engine/examples/kv_books.rs >"$dir/crates/ikarus-engine/examples/kv_books.rs"
    # MAGNITUDE-012: these archives predate the B70 staging startup policy.
    install -Dm644 crates/ikarus-engine/examples/support/staging_ring.rs \
        "$dir/crates/ikarus-engine/examples/support/staging_ring.rs"
    (cd "$dir"
    patch -s -p1 <"$root/cache.patch"
    test -s crates/ikarus-engine/src/engine/resident/adaptive.rs
    python3 - <<'PY'
from pathlib import Path
p=Path('crates/ikarus-engine/examples/kv_books.rs')
s=p.read_text().replace("Resident::new(engine, B)?","Resident::new(engine, 1)?")
s=s.replace("    let t = Instant::now();","""    let seed=std::fs::read(&args[4])?;
    let mut images=Vec::new();
    let t = Instant::now();""").replace("dev.run(row, j * chunk","dev.run(0, j * chunk")
s=s.replace('    }\n    println!("prefill_ms=', '''        images.push(dev.save(0, PREFIX, 2 << 30)?);
        println!("image={row} bytes={}",images[row].bytes());
    }
    println!("prefill_and_save_ms=''')
s=s.replace("let image = dev.save(0, PREFIX, 2 << 30)?;", "dev.load(0,&images[0])?;")
s=s.replace("dev.load(0, &image)?;", "dev.load(0, &images[0])?;")
s=s.replace("image.bytes()", "images[0].bytes()").replace("drop(image);","""dev.adaptive_start()?;
    for (i,img) in images.iter().enumerate(){ dev.load(i,img)?; }
    drop(images);
    dev.adaptive_reset(&seed,false,false)?;
    println!("cache=6927 slots=8 restored");""")
s=s.replace("outputs.extend(rows);","""outputs.extend(rows);
        let _=dev.adaptive_stats();
        if (i+1)%40==0 {println!("step={}",i+1);}""")
# The optional exec must precede File::create_new and Model::load.
entry = '    let mut o = LoadOptions::new(&args[1]);'
assert s.count(entry) == 1 and s.count('    let raw = ') == 1
s = s.replace(entry, '').replace('    let raw = ', entry + """
    staging_ring::prepare(o.pci_device_id == ikarus_loader::model::B70)?;
    let raw = """)
s += '\n#[path = "support/staging_ring.rs"]\nmod staging_ring;\n'
p.write_text(s)
PY
    export CARGO_TARGET_DIR="$dir/target"
    cargo build -j 5 --release --offline --locked -p ikarus-engine --example kv_books
    ) >"$dir/build.log" 2>&1 &
    pids+=("$!")
done
result=0
for pid in "${pids[@]}";do wait "$pid" || result=1;done
exit "$result"
