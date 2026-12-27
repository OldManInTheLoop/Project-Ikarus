//! Expertenprofil: wie oft der Decode jeden Experten braucht, über Neustarts hinweg. Vorbild XeStrata (`--expert-profile-save`).
//! Es füllt den Pool beim Start und zählt danach bei der Wahl der Plätze mit. Welche Experten rechnen, bestimmt allein der Router.
//! `IKARUS_EXPERT_PROFILE=<Datei>`; ohne die Variable oder mit leerem Wert ist alles wie ohne Profil.
use std::{fs, io, path::{Path, PathBuf}, thread::JoinHandle, time::{Duration, Instant}};

const MAGIC: &[u8; 8] = b"IKEXPRT1";
const EVERY: Duration = Duration::from_secs(300);

/// Zähler einer Schicht: Bytes je Experte (Kennung des Modells), Decode-Schritte, Schritte je Experte.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Seen { pub(super) bytes: u32, pub(super) runs: f32, pub(super) of: Vec<f32> }

fn encode(v: &[Seen]) -> Vec<u8> {
    let mut o = MAGIC.to_vec();
    for n in [v.len(), v[0].of.len()] { o.extend((n as u32).to_le_bytes()); }
    for s in v {
        o.extend(s.bytes.to_le_bytes());
        for f in std::iter::once(&s.runs).chain(&s.of) { o.extend(f.to_le_bytes()); }
    }
    o
}
/// `like`: Form des geladenen Modells.
fn decode(b: &[u8], like: &[Seen]) -> Result<Vec<Seen>, &'static str> {
    let head = encode(like);
    if b.len() != head.len() || b[..16] != head[..16] { return Err("gehört nicht zu diesem Modell oder ist beschädigt"); }
    let w = b[16..].as_chunks::<4>().0;
    let out: Vec<Seen> = w.chunks(2 + like[0].of.len()).map(|c| Seen { bytes: u32::from_le_bytes(c[0]), runs: f32::from_le_bytes(c[1]), of: c[2..].iter().map(|f| f32::from_le_bytes(*f)).collect() }).collect();
    if out.iter().zip(like).any(|(a, b)| a.bytes != b.bytes) { return Err("gehört zu einem anderen Modell"); }
    if out.iter().any(|s| !s.runs.is_finite() || s.runs < 0.0 || s.of.iter().any(|f| !(0.0..=s.runs).contains(f))) { return Err("ist beschädigt"); }
    Ok(out)
}
/// Erst daneben schreiben, dann umbenennen: Ein Abbruch lässt die alte Datei ganz.
fn write(path: &Path, data: &[u8]) -> io::Result<()> {
    if let Some(d) = path.parent() { fs::create_dir_all(d)?; }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}", std::process::id()));
    fs::write(&tmp, data).and_then(|()| fs::rename(&tmp, path)).inspect_err(|_| { let _ = fs::remove_file(&tmp); })
}

pub(super) struct Profile { path: PathBuf, last: Instant, writer: Option<JoinHandle<()>> }
impl Profile {
    pub(super) fn from_env() -> Option<PathBuf> { std::env::var_os("IKARUS_EXPERT_PROFILE").filter(|v| !v.is_empty()).map(Into::into) }
    /// Datei lesen. Eine unpassende bleibt liegen und wird nicht überschrieben (`None`).
    pub(super) fn open(path: PathBuf, like: &[Seen]) -> (Option<Self>, Option<Vec<Seen>>) {
        let ours = |path| Some(Profile { path, last: Instant::now(), writer: None });
        match fs::read(&path) {
            Ok(b) => match decode(&b, like) {
                Ok(v) => (ours(path), Some(v)),
                Err(e) => { eprintln!("Expertenprofil {} {e}: nicht benutzt, wird nicht überschrieben", path.display()); (None, None) }
            },
            Err(e) if e.kind() == io::ErrorKind::NotFound => (ours(path), None),
            Err(e) => { eprintln!("Expertenprofil {}: {e}", path.display()); (None, None) }
        }
    }
    pub(super) fn due(&self) -> bool { self.last.elapsed() >= EVERY }
    #[cfg(test)]
    pub(super) fn make_due(&mut self) { self.last = Instant::now().checked_sub(EVERY).unwrap(); }
    /// Speichert in einem eigenen Thread, damit die Karte nicht auf die Platte wartet.
    pub(super) fn save(&mut self, v: &[Seen]) {
        self.wait();
        self.last = Instant::now();
        let (path, data) = (self.path.clone(), encode(v));
        self.writer = std::thread::Builder::new().name("expertenprofil".into()).spawn(move || if let Err(e) = write(&path, &data) { eprintln!("Expertenprofil {}: {e}", path.display()); }).ok();
    }
    pub(super) fn wait(&mut self) { if let Some(w) = self.writer.take() { let _ = w.join(); } }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_survives_a_restart_and_foreign_files_stay() {
        let dir = std::env::temp_dir().join(format!("ikarus-profil-{}", std::process::id()));
        let path = dir.join("neu/a.experts");
        let mut v: Vec<Seen> = (0..3).map(|l| Seen { bytes: 64 + l, runs: 9.0, of: (0..8).map(|e| e as f32).collect() }).collect();
        let (p, none) = Profile::open(path.clone(), &v);
        assert!(none.is_none());
        let mut p = p.unwrap();
        for _ in 0..2 { p.save(&v); }
        p.wait();
        assert_eq!(Profile::open(path.clone(), &v).1.unwrap(), v);
        assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
        // Anderes Modell, abgeschnitten, unsinnige Zahl: nicht benutzt und nicht überschrieben.
        let good = fs::read(&path).unwrap();
        v[1].bytes = 7;
        assert!(matches!(Profile::open(path.clone(), &v), (None, None)));
        v[1].bytes = 65;
        for bad in [good[..good.len() - 4].to_vec(), [&good[..good.len() - 4], &f32::NAN.to_le_bytes()].concat(), Vec::new()] {
            fs::write(&path, &bad).unwrap();
            assert!(matches!(Profile::open(path.clone(), &v), (None, None)));
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
