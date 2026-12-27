//! Der Qwen4-Dateisatz: alle GGUF-Shards zusammen, geprüft als Einheit.

use crate::gguf::{Error, GgufFile, Result, TensorInfo};
use std::path::Path;

/// Ein Tensor mit seiner Herkunft im Dateisatz.
#[derive(Clone, Copy, Debug)]
pub struct Located<'a> {
    pub shard: usize,
    pub info: &'a TensorInfo,
    /// Absoluter Versatz in der Shard-Datei.
    pub file_offset: u64,
}

#[derive(Debug)]
pub struct Dataset {
    /// Shards in der Reihenfolge `split.no`.
    pub shards: Vec<GgufFile>,
}

fn bad<T>(s: impl Into<String>) -> Result<T> { Err(Error::Format(s.into())) }

impl Dataset {
    /// Öffnet den ersten Shard und findet die übrigen über das Namensschema
    /// `…-00001-of-0000N.gguf`. Ein einzelnes GGUF ohne Split ist erlaubt.
    pub fn open(first: impl AsRef<Path>) -> Result<Self> {
        let first = first.as_ref();
        let s0 = GgufFile::open(first)?;
        let count = s0.get("split.count").and_then(|v| v.as_u64()).unwrap_or(1);
        if count == 0 || count > 64 { return bad(format!("split.count {count}")); }
        let mut shards = vec![s0];
        if count > 1 {
            let name = first.file_name().and_then(|n| n.to_str()).ok_or_else(|| Error::Format("Dateiname".into()))?;
            let pat = format!("-00001-of-{count:05}.gguf");
            let stem = name.strip_suffix(&pat).ok_or_else(|| Error::Format(format!("{name}: kein Split-Name …{pat}")))?;
            for i in 2..=count {
                let p = first.with_file_name(format!("{stem}-{i:05}-of-{count:05}.gguf"));
                shards.push(GgufFile::open(&p)?);
            }
        }
        let me = Dataset { shards };
        me.check()?;
        Ok(me)
    }

    fn check(&self) -> Result<()> {
        let count = self.shards.len() as u64;
        let mut total = 0u64;
        for (i, s) in self.shards.iter().enumerate() {
            if count > 1 {
                let no = s.get("split.no").and_then(|v| v.as_u64());
                let c = s.get("split.count").and_then(|v| v.as_u64());
                if no != Some(i as u64) || c != Some(count) {
                    return bad(format!("{}: split.no {no:?} / split.count {c:?}, erwartet {i} / {count}", s.path.display()));
                }
            }
            total += s.tensors.len() as u64;
        }
        if count > 1 {
            let want = self.shards[0].get("split.tensors.count").and_then(|v| v.as_u64());
            if want != Some(total) { return bad(format!("split.tensors.count {want:?}, gefunden {total}")); }
        }
        let mut names: Vec<&str> = self.shards.iter().flat_map(|s| s.tensors.iter().map(|t| t.name.as_str())).collect();
        names.sort_unstable();
        if let Some(w) = names.windows(2).find(|w| w[0] == w[1]) { return bad(format!("Tensor {} in mehreren Shards", w[0])); }
        Ok(())
    }

    /// Metadaten stehen im ersten Shard.
    pub fn meta(&self) -> &GgufFile { &self.shards[0] }

    pub fn architecture(&self) -> Option<&str> { self.meta().get("general.architecture").and_then(|v| v.as_str()) }

    pub fn tensors(&self) -> impl Iterator<Item = Located<'_>> {
        self.shards.iter().enumerate().flat_map(|(i, s)| s.tensors.iter().map(move |t| Located { shard: i, info: t, file_offset: s.abs_offset(t) }))
    }

    pub fn tensor(&self, name: &str) -> Option<Located<'_>> { self.tensors().find(|l| l.info.name == name) }

    pub fn tensor_count(&self) -> usize { self.shards.iter().map(|s| s.tensors.len()).sum() }
}
