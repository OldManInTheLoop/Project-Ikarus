//! PREFILL-001: prompt processing for Qwen4-35B.
#![deny(unsafe_code)]

#[cfg(feature = "level-zero")]
#[allow(unsafe_code)]
pub mod level_zero;

#[cfg(feature = "level-zero")]
#[allow(unsafe_code)]
pub mod pixtral;
#[cfg(feature = "level-zero")]
#[allow(unsafe_code)]
pub mod vit;

pub mod attention;
pub mod forward;
pub mod indexer;
pub mod qsa;

/// Ab so vielen Zeilen laufen HC_UP_MIX und (Opt-in) GDN_CK32 (B70: 192 gleichauf, 128 langsamer). Der Wert
/// liegt über der Grenze gemeinsamer Starts (32..=192), damit eine Folge allein und im Paar gleich rechnet.
pub const FAST_PROFILE_FROM: u32 = 193;

/// Schnellprofil des Fast-Prefills, Standard an: WG_L1 und HC_UP_MIX, bitgleich zum Lauf ohne Profil.
/// Opt-in bleiben GDN_CK32 (schlechtere NLL an 32 Buchabschnitten), F16_EO_G (zusätzliche Rundung),
/// SHEXP_FUSE und HC_DOWN_PRE (kein Zeitgewinn).
/// `IKARUS_<Name>=0` schaltet einen Teil ab,
/// `IKARUS_FAST_PROFILE=0` alle, die nicht einzeln auf 1 stehen.
pub fn fast_switch(name: &str) -> bool {
    let var = |n: &str| std::env::var(n).ok();
    switch_on(var(name).as_deref(), var("IKARUS_FAST_PROFILE").as_deref())
}
/// Decode-Profil: P1_GEMV, P1_QSA (16 Teilungen), P1_ROUTER, P1_HC_FUSE, P2_GEMV (P2_Q5K, P2_IQ4XS), P2_Q4K, P2_Q6K_PLANAR.
/// Alle rechnen bitgleich zu den Einzelstarts. `IKARUS_<Name>=0` schaltet einen Teil ab,
/// `IKARUS_DECODE_PROFILE=0` alle, die nicht einzeln auf 1 stehen.
pub fn decode_switch(name: &str) -> bool {
    let var = |n: &str| std::env::var(n).ok();
    switch_on(var(name).as_deref(), var("IKARUS_DECODE_PROFILE").as_deref())
}
/// Schalter mit Sammelname (`IKARUS_P2_GEMV` für Q5_K und IQ4_XS): der eigene Name geht vor, dann der Sammelname, dann das Profil.
pub fn decode_switch_group(name: &str, group: &str) -> bool {
    let var = |n: &str| std::env::var(n).ok();
    switch_on(var(name).or_else(|| var(group)).as_deref(), var("IKARUS_DECODE_PROFILE").as_deref())
}
fn switch_on(own: Option<&str>, profile: Option<&str>) -> bool {
    match own {
        Some(v) => v == "1",
        None => profile != Some("0"),
    }
}

pub const MAX_TOKENS: usize = 262_144;
pub const VOCAB: u32 = 248_320;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Empty,
    Context,
    InvalidId(usize),
    NoBudget,
    BadPosition,
    NonFinite,
    Shape,
}

/// Borrow only the uncached suffix. Positions are absolute within a sequence.
#[derive(Debug, Clone, Copy)]
pub struct Prompt<'a> {
    generation: u64,
    prefix: usize,
    ids: &'a [u32],
}

impl<'a> Prompt<'a> {
    /// Reserve output space before submitting the first layer. No silent shortening.
    pub fn new(
        generation: u64,
        prefix: usize,
        ids: &'a [u32],
        reserve: usize,
        context: usize,
    ) -> Result<Self, Error> {
        if ids.is_empty() {
            return Err(Error::Empty);
        }
        if context > MAX_TOKENS
            || prefix
                .checked_add(ids.len())
                .and_then(|end| end.checked_add(reserve))
                .is_none_or(|end| end > context)
        {
            return Err(Error::Context);
        }
        if let Some(i) = ids.iter().position(|&id| id >= VOCAB) {
            return Err(Error::InvalidId(prefix + i));
        }
        Ok(Self {
            generation,
            prefix,
            ids,
        })
    }

    /// Replanning from the confirmed cursor is safe after cancellation.
    /// A speculative block never advances the cursor on its own.
    pub fn block(&self, confirmed: usize, budget: usize) -> Result<Option<Block<'a>>, Error> {
        let offset = confirmed
            .checked_sub(self.prefix)
            .ok_or(Error::BadPosition)?;
        let suffix = self.ids.get(offset..).ok_or(Error::BadPosition)?;
        if suffix.is_empty() {
            return Ok(None);
        }
        if budget == 0 {
            return Err(Error::NoBudget);
        }
        let count = budget.min(suffix.len());
        Ok(Some(Block {
            generation: self.generation,
            start: confirmed,
            ids: &suffix[..count],
            last: count == suffix.len(),
        }))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Block<'a> {
    generation: u64,
    start: usize,
    ids: &'a [u32],
    last: bool,
}

impl<'a> Block<'a> {
    pub fn generation(self) -> u64 {
        self.generation
    }
    pub fn start(self) -> usize {
        self.start
    }
    pub fn ids(self) -> &'a [u32] {
        self.ids
    }
    pub fn end(self) -> usize {
        self.start + self.ids.len()
    }
    /// Physical M for an eight-row matrix tile. Never commit padded rows.
    pub fn padded_rows(self) -> usize {
        self.ids.len().next_multiple_of(8)
    }
    /// Local row for the first sampling decision, only on the final block.
    pub fn logits_row(self) -> Option<usize> {
        self.last.then_some(self.ids.len() - 1)
    }
}

#[cfg(feature = "level-zero")]
#[allow(unsafe_code)]
pub mod flash_gemm;
#[cfg(feature = "level-zero")]
#[allow(unsafe_code)]
pub mod nano;
#[allow(unsafe_code)]
pub mod row_dense;
#[allow(unsafe_code)]
pub mod row_q8;
#[cfg(feature = "level-zero")]
#[allow(unsafe_code)]
pub mod row_experts;
#[cfg(feature = "level-zero")]
#[allow(unsafe_code)]
pub mod xmx;

#[cfg(test)]
mod switch_tests {
    use super::switch_on;
    #[test]
    fn profile_is_on_and_each_part_can_be_disabled() {
        assert!(switch_on(None, None));
        assert!(!switch_on(None, Some("0")));
        assert!(!switch_on(Some("0"), None));
        assert!(switch_on(Some("1"), Some("0")));
    }
    #[test]
    fn decode_profile_is_on_without_environment() {
        const NAMES: [&str; 6] = ["IKARUS_P1_GEMV", "IKARUS_P1_QSA", "IKARUS_P1_ROUTER", "IKARUS_P1_HC_FUSE", "IKARUS_P2_Q4K", "IKARUS_P2_Q6K_PLANAR"];
        if std::env::vars().any(|(k, _)| k.starts_with("IKARUS_")) { return; }
        assert!(NAMES.iter().all(|n| super::decode_switch(n)));
        assert!(super::decode_switch_group("IKARUS_P2_Q5K", "IKARUS_P2_GEMV"));
        assert!(super::decode_switch_group("IKARUS_P2_IQ4XS", "IKARUS_P2_GEMV"));
    }
}
