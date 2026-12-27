/// Deterministic per-request sampling RNG.
///
/// The rebuild derives the RNG for an output token from `(seed, generated_index)`.
/// That keeps sampling independent of batch order and of other clients. The
/// generator is SplitMix64; one `next_unit_f64` draw is consumed for each
/// non-greedy sampled token.
#[derive(Debug, Clone)]
pub struct SamplingRng {
    state: u64,
}

impl SamplingRng {
    /// Create a generator from an explicit seed.
    pub fn from_seed(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Derive the generator for one output position.
    ///
    /// The derivation is a pure function of `(seed, generated_index)`. It does
    /// not consume state from other requests and is stable across batch sizes.
    pub fn for_token(seed: u64, generated_index: u32) -> Self {
        let mixed = seed ^ (generated_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self { state: mixed }
    }

    /// Gumbel noise of one token at this position.
    fn gumbel(&self, token: u32) -> f64 {
        let mut one = Self { state: self.state ^ (token as u64 + 1).wrapping_mul(0xd6e8_feb8_6659_fd93) };
        let u = ((one.next_u64() >> 12) as f64 + 0.5) * (1.0 / ((1u64 << 52) as f64));
        -(-u.ln()).ln()
    }

    /// Next 64-bit SplitMix64 output.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform value in `[0, 1)` with 53 random bits.
    pub fn next_unit_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform value in `[0, 1)` with 24 random bits.
    pub fn next_unit_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / ((1u32 << 24) as f32))
    }
}

/// Noise of one output position, a pure function of `(seed, generated_index, token)`. The token with the highest sum of
/// `logit / temperature` and noise is a draw from the softmax (Gumbel). Two similar distributions under the same noise mostly
/// give the same token, that is what a draft needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Noise { pub seed: u64, pub index: u32, pub temperature: f32, pub min_p: f32 }

impl Noise {
    /// Winner among `(token, logit)` and its lead over the second, infinite if there is none. The first wins a tie.
    pub fn pick(&self, rows: impl Iterator<Item = (u32, f32)>) -> Option<(u32, f64)> {
        let (rng, scale) = (SamplingRng::for_token(self.seed, self.index), 1.0 / self.temperature as f64);
        let (mut best, mut second) = (None, f64::NEG_INFINITY);
        for (token, logit) in rows {
            let s = logit as f64 * scale + rng.gumbel(token);
            match best {
                Some((_, b)) if s <= b => second = second.max(s),
                _ => { if let Some((_, b)) = best { second = b; } best = Some((token, s)); }
            }
        }
        best.map(|(t, s)| (t, s - second))
    }
    /// The draft for this position from the logits of a small head, `ids` names its rows: token and chance of a hit. The chance
    /// follows the lead, measured on 2517 places of Mistral 5 Nano (0.23 at zero, 0.50 at 2.6, 0.79 at 8).
    pub fn draft(&self, logits: &[f32], ids: &[u32]) -> Option<(u32, f32)> {
        // Only few rows can win. The highest logit of each block tells where they are.
        let high: Vec<f32> = logits.chunks(256).map(|b| {
            let mut m = [f32::NEG_INFINITY; 16];
            for c in b.chunks(16) { for (m, &v) in m.iter_mut().zip(c) { *m = if v > *m { v } else { *m }; } }
            m.into_iter().fold(f32::NEG_INFINITY, f32::max)
        }).collect();
        let floor = high.iter().copied().fold(f32::NEG_INFINITY, f32::max) + self.min_p.max(1e-4).ln();
        let blocks = logits.chunks(256).zip(ids.chunks(256)).zip(&high).filter(|b| *b.1 >= floor);
        let (token, lead) = self.pick(blocks.flat_map(|((v, id), _)| v.iter().zip(id)).filter(|(v, _)| **v >= floor).map(|(v, id)| (*id, *v)))?;
        Some((token, 1.0 - 0.775 * (-0.17 * lead).exp() as f32))
    }
}
