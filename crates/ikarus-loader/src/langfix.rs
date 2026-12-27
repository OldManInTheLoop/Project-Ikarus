//! Sprachfix-Datei (Format IKLFX001).
//!
//! Aufbau (little endian): Magic `IKLFX001`, u32 K (Sprachen), H (Hidden), V (Vokabular),
//! C (Schriftklassen), f32 beta, t0, t1, rho, K × 16 B Sprachnamen (NUL-terminiert),
//! f32 D[K·H], f32 b[K], f32 U[C·K], u8 Klasse je Token [V]. Die Datei endet genau dort.
//! Format bestimmt aus der Datei `qwen4-langfix-v4.lfx` (496.880 B = 8+16+16+480+245.760+120+2.160+248.320).

use crate::gguf::{Error, Result};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Langfix {
    pub k: usize,
    pub h: usize,
    pub v: usize,
    pub c: usize,
    pub beta: f32,
    pub t0: f32,
    pub t1: f32,
    pub rho: f32,
    pub langs: Vec<String>,
    /// K × H, zeilenweise je Sprache.
    pub d: Vec<f32>,
    pub b: Vec<f32>,
    /// C × K, zeilenweise je Klasse.
    pub u: Vec<f32>,
    /// Schriftklasse je Token-ID.
    pub class_of_token: Vec<u8>,
}

fn bad<T>(s: impl Into<String>) -> Result<T> { Err(Error::Format(format!("Sprachfix: {}", s.into()))) }

struct Cur<'a> { b: &'a [u8], o: usize }
impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.o.checked_add(n).filter(|&e| e <= self.b.len());
        let Some(end) = end else { return bad(format!("Datei endet bei {} vor {} weiteren Bytes", self.b.len(), n)) };
        let s = &self.b[self.o..end];
        self.o = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        let raw = self.take(n.checked_mul(4).ok_or_else(|| Error::Format("Sprachfix: Größe läuft über".into()))?)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }
}

impl Langfix {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> { Self::parse(&std::fs::read(path)?) }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut c = Cur { b: bytes, o: 0 };
        if c.take(8)? != b"IKLFX001" { return bad("kein IKLFX001-Kopf"); }
        let (k, h, v, cl) = (c.u32()? as usize, c.u32()? as usize, c.u32()? as usize, c.u32()? as usize);
        if k == 0 || k > 256 || h == 0 || h > 1 << 16 || v == 0 || v > 1 << 24 || cl == 0 || cl > 256 {
            return bad(format!("unplausible Dimensionen K={k} H={h} V={v} C={cl}"));
        }
        let hdr = c.f32s(4)?;
        let mut langs = Vec::with_capacity(k);
        for _ in 0..k {
            let s = c.take(16)?;
            let end = s.iter().position(|&x| x == 0).unwrap_or(16);
            let name = std::str::from_utf8(&s[..end]).map_err(|_| Error::Format("Sprachfix: Sprachname kein UTF-8".into()))?;
            if name.is_empty() { return bad("leerer Sprachname"); }
            langs.push(name.to_owned());
        }
        let d = c.f32s(k * h)?;
        let b = c.f32s(k)?;
        let u = c.f32s(cl * k)?;
        let class_of_token = c.take(v)?.to_vec();
        if c.o != bytes.len() { return bad(format!("{} überzählige Bytes", bytes.len() - c.o)); }
        if let Some(&x) = class_of_token.iter().find(|&&x| x as usize >= cl) { return bad(format!("Klasse {x} ≥ C={cl}")); }
        if hdr.iter().chain(&d).chain(&b).chain(&u).any(|x| !x.is_finite()) { return bad("nicht-endliche Werte"); }
        Ok(Langfix { k, h, v, c: cl, beta: hdr[0], t0: hdr[1], t1: hdr[2], rho: hdr[3], langs, d, b, u, class_of_token })
    }

    /// Passt die Datei zum Modell? Hidden-Größe und Vokabular müssen übereinstimmen.
    pub fn check_model(&self, hidden: usize, vocab: usize) -> Result<()> {
        if self.h != hidden || self.v != vocab {
            return bad(format!("passt nicht zum Modell: H={} V={}, Modell {hidden}/{vocab}", self.h, self.v));
        }
        Ok(())
    }
}
