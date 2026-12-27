#!/bin/bash
# Prüft vor dem ersten `cargo build`, ob alle Werkzeuge und Bibliotheken für Ikarus (Intel Xe2 / B70) vorhanden sind.
set -u

ok=0
fail=0
pass() { printf '[OK]   %s\n' "$1"; ok=$((ok + 1)); }
miss() { printf '[FEHL] %s\n' "$1"; fail=$((fail + 1)); }
warn() { printf '[WARN] %s\n' "$1"; }

echo "=== Ikarus Build- & Laufzeit-Prüfung ==="

if command -v rustc >/dev/null 2>&1; then
    pass "rustc: $(rustc --version)"
else
    miss "rustc nicht gefunden (Rust Edition 2024 erforderlich, z. B. via https://rustup.rs)"
fi

if command -v cargo >/dev/null 2>&1; then
    pass "cargo: $(cargo --version)"
else
    miss "cargo nicht gefunden"
fi

if command -v ocloc >/dev/null 2>&1; then
    ver=$(ocloc --version 2>&1 | head -n 1)
    pass "ocloc: ${ver:-vorhanden}"
else
    miss "ocloc nicht gefunden (Paket 'intel-ocloc' aus der Intel Compute Runtime installieren)"
fi

ICPX_BIN="${ICPX:-/opt/intel/oneapi/compiler/latest/bin/icpx}"
if [ -x "$ICPX_BIN" ] || command -v "$ICPX_BIN" >/dev/null 2>&1; then
    ver=$("$ICPX_BIN" --version 2>&1 | head -n 1)
    pass "icpx ($ICPX_BIN): $ver"
else
    miss "icpx nicht gefunden unter '$ICPX_BIN' (Intel oneAPI DPC++/C++ Compiler installieren oder ICPX=/pfad/zu/icpx setzen)"
fi

if ldconfig -p 2>/dev/null | grep -q 'libze_loader\.so'; then
    pass "Level Zero Loader (libze_loader.so) gefunden"
else
    miss "libze_loader.so nicht im ldconfig-Cache (Paket 'libze1' / 'level-zero-loader' installieren)"
fi

if ls /dev/dri/renderD* >/dev/null 2>&1; then
    if [ -r /dev/dri/renderD128 ] || ls /dev/dri/renderD* 2>/dev/null | xargs -r test -r; then
        pass "GPU-Renderknoten lesbar ($(ls /dev/dri/renderD* | tr '\n' ' '))"
    else
        warn "GPU-Renderknoten vorhanden, aber nicht lesbar (Benutzer in Gruppe 'render' aufnehmen)"
    fi
else
    warn "Kein /dev/dri/renderD* gefunden (Bauen auf CPU-Host möglich, Ausführen braucht Intel-GPU)"
fi

if command -v python3 >/dev/null 2>&1; then
    pass "python3 (optional für tools/log-days.py): $(python3 --version)"
else
    warn "python3 nicht gefunden (nur optional für 72h-Logrotation)"
fi

echo "=== Ergebnis: $ok OK, $fail fehlend ==="
if [ "$fail" -gt 0 ]; then
    echo "Bitte fehlende Abhängigkeiten gemäß BUILDING.md nachinstallieren."
    exit 1
fi
echo "Bereit für: cargo build --release -p ikarus-server --bin ikarus-server"
