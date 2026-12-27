use crate::error::SamplingError;

/// Sampling parameters for one request.
///
/// The filter order follows the provisional quality contract for the rebuild:
/// `penalties -> top_k -> top_p -> min_p -> temperature -> pick`.
/// It is documented in `README.md` and is subject to the open decision D1 on
/// the board. All values are request-scoped; the sampler has no global state.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// Temperature; `0.0` means deterministic argmax.
    pub temperature: f32,
    /// Keep the `top_k` largest logits; `0` disables the filter.
    pub top_k: usize,
    /// Nucleus threshold in `(0, 1]`; `1.0` disables the filter.
    pub top_p: f32,
    /// Minimum relative probability in `[0, 1]`; `0.0` disables the filter.
    pub min_p: f32,
    /// Presence penalty applied once per distinct token in the window.
    pub presence_penalty: f32,
    /// Frequency penalty applied once per occurrence in the window.
    pub frequency_penalty: f32,
    /// Repetition penalty; positive logits are divided, non-positive multiplied.
    pub repetition_penalty: f32,
    /// Number of most recent context tokens considered by penalties; `0` disables them.
    pub penalty_last_n: usize,
    /// Compute the selected token's log-probability (non-greedy only in this core).
    pub logprobs: bool,
    /// Upper bound on candidates considered by the non-greedy path after
    /// penalties, before `top_k`/`top_p`/`min_p`. `64` matches the sampled-path
    /// contract of the reference server; `0` means the exact full vocabulary
    /// (slower, intended for verification and rare-distribution fallbacks).
    pub candidate_cap: usize,
    /// Draw with [`Noise`] instead of one number for the whole distribution. The distribution is the same, but a draft made
    /// with the same noise is hit more often.
    pub shared_noise: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            penalty_last_n: 64,
            logprobs: false,
            candidate_cap: 64,
            shared_noise: false,
        }
    }
}

impl SamplingParams {
    fn finite(name: &'static str, value: f32) -> Result<(), SamplingError> {
        if value.is_finite() {
            Ok(())
        } else {
            Err(SamplingError::InvalidParameter(name))
        }
    }

    /// Reject values that have no defined sampling semantics.
    ///
    /// The HTTP/API layer remains responsible for its own range policy (for
    /// example clamping compatibility aliases). This core fails closed on
    /// non-finite values and on domains where the chain has no meaning.
    pub fn validate(&self) -> Result<(), SamplingError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SamplingError::InvalidParameter("temperature"));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(SamplingError::InvalidParameter("top_p"));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(SamplingError::InvalidParameter("min_p"));
        }
        Self::finite("presence_penalty", self.presence_penalty)?;
        Self::finite("frequency_penalty", self.frequency_penalty)?;
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(SamplingError::InvalidParameter("repetition_penalty"));
        }
        Ok(())
    }
}
