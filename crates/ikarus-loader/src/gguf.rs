//! GGUF-v3-Leser mit vollständiger Prüfung.
//!
//! Liest nur den Kopf (Metadaten und Tensorverzeichnis). Die Gewichtsdaten
//! bleiben unberührt und werden später bitgleich übertragen.

use crate::ggml::GgmlType;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

/// Schutzgrenzen gegen kaputte oder böswillige Köpfe.
const MAX_STRING: u64 = 64 << 20;
const MAX_ARRAY: u64 = 1 << 28;
const MAX_TENSORS: u64 = 1 << 20;
const MAX_KV: u64 = 1 << 16;
const MAX_DIMS: u32 = 8;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Format(String),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self { Error::Io(e) => write!(f, "E/A: {e}"), Error::Format(s) => write!(f, "GGUF: {s}") }
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error { fn from(e: std::io::Error) -> Self { Error::Io(e) } }
pub type Result<T> = std::result::Result<T, Error>;
fn bad<T>(s: impl Into<String>) -> Result<T> { Err(Error::Format(s.into())) }

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), F32(f32), Bool(bool),
    Str(String), U64(u64), I64(i64), F64(f64),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64), Value::U16(v) => Some(v as u64), Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64), Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64), Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self { Value::F32(v) => Some(v as f64), Value::F64(v) => Some(v), _ => self.as_u64().map(|v| v as f64) }
    }
    pub fn as_str(&self) -> Option<&str> { if let Value::Str(s) = self { Some(s) } else { None } }
    pub fn as_array(&self) -> Option<&[Value]> { if let Value::Array(a) = self { Some(a) } else { None } }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF-Reihenfolge: dims[0] ist die schnellste (zusammenhängende) Achse.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Versatz relativ zum Datenbeginn der Datei.
    pub offset: u64,
    pub bytes: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 { self.dims.iter().product() }
}

#[derive(Debug)]
pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub kv: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Absoluter Dateiversatz, an dem die Tensordaten beginnen.
    pub data_start: u64,
    pub file_len: u64,
}

struct Rd<R: Read> { r: R, pos: u64 }
impl<R: Read> Rd<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b).map_err(|e| if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::Format(format!("Kopf endet vorzeitig bei Byte {}", self.pos))
        } else { Error::Io(e) })?;
        self.pos += N as u64;
        Ok(b)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.bytes::<1>()?[0]) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.bytes()?)) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.bytes()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.bytes()?)) }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > MAX_STRING { return bad(format!("Zeichenkette mit {n} Bytes")); }
        let mut v = vec![0u8; n as usize];
        self.r.read_exact(&mut v)?;
        self.pos += n;
        String::from_utf8(v).map_err(|_| Error::Format("Zeichenkette ist kein UTF-8".into()))
    }
    fn value(&mut self, t: u32, depth: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => match self.u8()? { 0 => Value::Bool(false), 1 => Value::Bool(true), b => return bad(format!("Bool-Wert {b}")) },
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 2 { return bad("Arrays zu tief verschachtelt"); }
                let at = self.u32()?;
                let n = self.u64()?;
                if n > MAX_ARRAY { return bad(format!("Array mit {n} Einträgen")); }
                let mut v = Vec::with_capacity(n.min(1 << 20) as usize);
                for _ in 0..n { v.push(self.value(at, depth + 1)?); }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            t => return bad(format!("unbekannter Werttyp {t}")),
        })
    }
}

impl GgufFile {
    /// Liest und prüft den Kopf einer GGUF-Datei.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let f = File::open(&path)?;
        let file_len = f.metadata()?.len();
        let mut r = Rd { r: BufReader::with_capacity(1 << 20, f), pos: 0 };
        if &r.bytes::<4>()? != b"GGUF" { return bad("kein GGUF-Magic"); }
        let version = r.u32()?;
        if version != 3 { return bad(format!("GGUF-Version {version}, erwartet 3")); }
        let nt = r.u64()?;
        let nkv = r.u64()?;
        if nt > MAX_TENSORS || nkv > MAX_KV { return bad(format!("{nt} Tensoren / {nkv} Metadaten unplausibel")); }
        let mut kv = Vec::with_capacity(nkv as usize);
        for _ in 0..nkv {
            let k = r.string()?;
            let t = r.u32()?;
            let v = r.value(t, 0)?;
            if kv.iter().any(|(e, _): &(String, Value)| *e == k) { return bad(format!("Schlüssel {k} doppelt")); }
            kv.push((k, v));
        }
        let alignment = match kv.iter().find(|(k, _)| k == "general.alignment") {
            Some((_, v)) => v.as_u64().ok_or_else(|| Error::Format("general.alignment kein Integer".into()))?,
            None => 32,
        };
        if alignment == 0 || !alignment.is_power_of_two() { return bad(format!("Alignment {alignment}")); }
        let mut tensors = Vec::with_capacity(nt as usize);
        for _ in 0..nt {
            let name = r.string()?;
            let nd = r.u32()?;
            if nd == 0 || nd > MAX_DIMS { return bad(format!("{name}: {nd} Dimensionen")); }
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd { dims.push(r.u64()?); }
            let traw = r.u32()?;
            let ty = GgmlType::from_u32(traw).ok_or_else(|| Error::Format(format!("{name}: unbekannter Typ {traw}")))?;
            let offset = r.u64()?;
            let (be, bb) = ty.block();
            if dims.contains(&0) { return bad(format!("{name}: Dimension 0")); }
            let elems = dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d))
                .ok_or_else(|| Error::Format(format!("{name}: Elementzahl läuft über")))?;
            if dims[0] % be != 0 { return bad(format!("{name}: Zeilenlänge {} nicht durch Block {be} teilbar ({ty})", dims[0])); }
            let bytes = (elems / be).checked_mul(bb).ok_or_else(|| Error::Format(format!("{name}: Größe läuft über")))?;
            if tensors.iter().any(|t: &TensorInfo| t.name == name) { return bad(format!("Tensor {name} doppelt")); }
            tensors.push(TensorInfo { name, dims, ty, offset, bytes });
        }
        let data_start = r.pos.div_ceil(alignment) * alignment;
        let me = GgufFile { path, version, kv, tensors, alignment, data_start, file_len };
        me.check_layout()?;
        Ok(me)
    }

    /// Jeder Tensor liegt ausgerichtet, vollständig in der Datei, ohne Überlappung.
    fn check_layout(&self) -> Result<()> {
        let mut spans: Vec<(u64, u64, &str)> = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            if t.offset % self.alignment != 0 { return bad(format!("{}: Versatz {} nicht auf {} ausgerichtet", t.name, t.offset, self.alignment)); }
            let start = self.data_start.checked_add(t.offset).ok_or_else(|| Error::Format(format!("{}: Versatz läuft über", t.name)))?;
            let end = start.checked_add(t.bytes).ok_or_else(|| Error::Format(format!("{}: Ende läuft über", t.name)))?;
            if end > self.file_len { return bad(format!("{}: endet bei {end}, Datei hat {} Bytes", t.name, self.file_len)); }
            spans.push((start, end, &t.name));
        }
        spans.sort_unstable();
        for w in spans.windows(2) {
            if w[1].0 < w[0].1 { return bad(format!("{} überlappt {}", w[0].2, w[1].2)); }
        }
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<&Value> { self.kv.iter().find(|(k, _)| k == key).map(|(_, v)| v) }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> { self.tensors.iter().find(|t| t.name == name) }
    /// Absoluter Dateiversatz eines Tensors.
    pub fn abs_offset(&self, t: &TensorInfo) -> u64 { self.data_start + t.offset }
    pub fn weight_bytes(&self) -> u64 { self.tensors.iter().map(|t| t.bytes).sum() }
}
