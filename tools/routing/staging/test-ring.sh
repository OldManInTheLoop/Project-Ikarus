#!/bin/bash
# MAGNITUDE-012: CPU-only probe. Exercise the real exec, including arguments.
set -eu
cd "$(git rev-parse --show-toplevel)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp crates/ikarus-engine/examples/support/staging_ring.rs "$tmp"
cat >"$tmp/main.rs" <<'RS'
mod staging_ring;
fn main() -> std::io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    staging_ring::prepare(args[1]=="b70")?;
    assert_eq!(args[2], "a b");
    assert_eq!(args[3], "");
    for k in ["NEOReadDebugKeys", "DirectSubmissionBufferPlacement", "DirectSubmissionPCIBarrier"] {
        print!("{}",std::env::var(k).unwrap_or("-".into()));
    }
    Ok(())
}
RS
rustc --edition 2024 -D warnings "$tmp/main.rs" -o "$tmp/probe"
probe(){
    local gpu=$1
    shift
    timeout 3 env -i "$@" "$tmp/probe" "$gpu" "a b" ""
}
test "$(probe b70)" = 11-
test "$(probe other)" = ---
test "$(probe b70 IKARUS_STAGING_RING=driver)" = ---
test "$(probe b70 IKARUS_STAGING_RING=ram)" = 11-
test "$(probe b70 NEOReadDebugKeys=1)" = 11-
test "$(probe b70 NEOReadDebugKeys=0)" = 0--
test "$(probe b70 NEOReadDebugKeys=1 DirectSubmissionBufferPlacement=0)" = 10-
test "$(probe b70 DirectSubmissionPCIBarrier=1)" = 111
if probe b70 IKARUS_STAGING_RING=invalid 2>"$tmp/error"; then exit 1; fi
grep -q 'IKARUS_STAGING_RING' "$tmp/error"
echo '9 staging startup checks passed'
