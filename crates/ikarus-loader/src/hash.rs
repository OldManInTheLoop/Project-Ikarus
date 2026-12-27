//! SHA-256 der Modelldateien mit Cache.
//!
//! Der Cache ist eine Textdatei mit einer Zeile je Datei:
//! `<sha256-hex> <größe> <mtime_ns> <inode> <dev> <kanonischer pfad>`.
//! Ein Eintrag gilt nur, wenn Größe, mtime, Inode und Gerät unverändert sind;
//! sonst wird neu gerechnet. Kein Treffer ist nie ein Fehler, nur Mehrarbeit.

use crate::gguf::{Error, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp { size: u64, mtime_ns: i128, ino: u64, dev: u64 }

fn stamp(p: &Path) -> Result<Stamp> {
    let m = std::fs::metadata(p)?;
    Ok(Stamp { size: m.len(), mtime_ns: m.mtime() as i128 * 1_000_000_000 + m.mtime_nsec() as i128, ino: m.ino(), dev: m.dev() })
}

pub fn hex(d: &[u8; 32]) -> String { d.iter().map(|b| format!("{b:02x}")).collect() }

/// SHA-256 einer Datei, ohne Cache. Liest in 8-MiB-Blöcken.
pub fn sha256_file(p: &Path) -> Result<[u8; 32]> {
    let mut f = File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 { break; }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().into())
}

pub struct HashCache { path: PathBuf }

impl HashCache {
    pub fn new(path: impl Into<PathBuf>) -> Self { HashCache { path: path.into() } }

    /// Standardort: `$XDG_CACHE_HOME/ikarus/sha256.txt` bzw. `~/.cache/ikarus/sha256.txt`.
    pub fn default_location() -> Option<Self> {
        let base = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
        Some(Self::new(base.join("ikarus/sha256.txt")))
    }

    fn entries(&self) -> Vec<(String, Stamp, PathBuf)> {
        let Ok(s) = std::fs::read_to_string(&self.path) else { return Vec::new() };
        s.lines().filter_map(|l| {
            let mut it = l.splitn(6, ' ');
            let h = it.next()?.to_owned();
            let st = Stamp { size: it.next()?.parse().ok()?, mtime_ns: it.next()?.parse().ok()?, ino: it.next()?.parse().ok()?, dev: it.next()?.parse().ok()? };
            (h.len() == 64).then_some((h, st, PathBuf::from(it.next()?)))
        }).collect()
    }

    /// SHA-256 einer Datei; aus dem Cache, wenn die Datei unverändert ist. Rückgabe: (Hex, aus Cache?).
    pub fn sha256(&self, p: &Path) -> Result<(String, bool)> {
        let canon = std::fs::canonicalize(p)?;
        let st = stamp(&canon)?;
        let mut es = self.entries();
        if let Some((h, _, _)) = es.iter().find(|(_, s, q)| *q == canon && *s == st) { return Ok((h.clone(), true)); }
        let h = hex(&sha256_file(&canon)?);
        if stamp(&canon)? != st { return Err(Error::Format(format!("{} hat sich beim Hashen geändert", canon.display()))); }
        es.retain(|(_, _, q)| *q != canon);
        es.push((h.clone(), st, canon));
        if let Some(d) = self.path.parent() { std::fs::create_dir_all(d)?; }
        let tmp = self.path.with_extension("tmp");
        let body: String = es.iter().map(|(h, s, q)| format!("{h} {} {} {} {} {}\n", s.size, s.mtime_ns, s.ino, s.dev, q.display())).collect();
        std::fs::write(&tmp, body)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok((h, false))
    }

    /// Prüft eine Datei gegen einen erwarteten Hash.
    pub fn verify(&self, p: &Path, expected_hex: &str) -> Result<()> {
        let (h, _) = self.sha256(p)?;
        if !h.eq_ignore_ascii_case(expected_hex) {
            return Err(Error::Format(format!("{}: SHA-256 {h}, erwartet {expected_hex}", p.display())));
        }
        Ok(())
    }
}
