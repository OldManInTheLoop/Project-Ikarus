//! CPU implementation of the IKLFX001 language-fix logit bias.
//!
//! The loader owns the file format (`ikarus_loader::langfix::Langfix`). This
//! module owns the probe/gate/class-bias arithmetic and the sampler transform.
//! The hidden vector belongs to the row passed by the decoder; the transform is
//! therefore constructed per row.

use ikarus_loader::langfix::Langfix;

use crate::error::SamplingError;
use crate::sampling::LogitTransform;

fn invalid(message: &str) -> SamplingError {
    SamplingError::TransformFailed(format!("langfix: {message}"))
}

fn validate(lfx: &Langfix, hidden: &[f32]) -> Result<(), SamplingError> {
    if hidden.len() != lfx.h {
        return Err(invalid("hidden length does not match H"));
    }
    if lfx.k == 0 || lfx.h == 0 || lfx.v == 0 || lfx.c == 0 {
        return Err(invalid("zero dimension"));
    }
    if lfx.d.len() != lfx.k * lfx.h
        || lfx.b.len() != lfx.k
        || lfx.u.len() != lfx.c * lfx.k
        || lfx.class_of_token.len() != lfx.v
    {
        return Err(invalid("inconsistent table lengths"));
    }
    if lfx
        .class_of_token
        .iter()
        .any(|&class| class as usize >= lfx.c)
    {
        return Err(invalid("token class outside C"));
    }
    if [lfx.beta, lfx.t0, lfx.t1, lfx.rho]
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(invalid("non-finite header scalar"));
    }
    if lfx
        .d
        .iter()
        .chain(&lfx.b)
        .chain(&lfx.u)
        .any(|v| !v.is_finite())
    {
        return Err(invalid("non-finite table value"));
    }
    Ok(())
}

/// Compute the class bias in f64 and round once to f32 per class.
///
/// Formula (IKLFX001 v4): `p = softmax(D*h + b)`, optional gate
/// `g = clamp((max(p)-t0)/(t1-t0), 0, 1)`, `corr_c = sum_k U[c,k] p_k`,
/// `m_c = max_{k:p_k >= min(max(p),rho)} U[c,k]` for a class used by a
/// language, `bias_c = beta * (g*corr_c + (1-g)*m_c)`. For files without a
/// gate (`t1 <= t0`) the bias is `beta * corr_c`.
pub fn class_bias(lfx: &Langfix, hidden: &[f32]) -> Result<Vec<f32>, SamplingError> {
    validate(lfx, hidden)?;

    let k = lfx.k;
    let mut probabilities = vec![0.0f64; k];
    for (index, probability) in probabilities.iter_mut().enumerate() {
        let row = &lfx.d[index * lfx.h..(index + 1) * lfx.h];
        let mut sum = 0.0f64;
        for (&weight, &value) in row.iter().zip(hidden.iter()) {
            sum += weight as f64 * value as f64;
        }
        *probability = sum + lfx.b[index] as f64;
    }
    let max_logit = probabilities
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut normalizer = 0.0f64;
    for probability in probabilities.iter_mut() {
        *probability = (*probability - max_logit).exp();
        normalizer += *probability;
    }
    if !normalizer.is_finite() || normalizer <= 0.0 {
        return Err(invalid("probe normalizer is not finite"));
    }
    let mut max_probability = 0.0f64;
    for probability in probabilities.iter_mut() {
        *probability /= normalizer;
        if *probability > max_probability {
            max_probability = *probability;
        }
    }

    let has_gate = lfx.t1 > lfx.t0;
    let gate = if has_gate {
        ((max_probability - lfx.t0 as f64) / (lfx.t1 as f64 - lfx.t0 as f64)).clamp(0.0, 1.0)
    } else {
        1.0f64
    };
    let threshold = max_probability.min(lfx.rho as f64);
    let keep: Vec<bool> = if has_gate {
        probabilities
            .iter()
            .map(|probability| *probability >= threshold)
            .collect()
    } else {
        vec![true; k]
    };

    let mut bias = vec![0.0f32; lfx.c];
    for (class_index, bias_value) in bias.iter_mut().enumerate() {
        let class = &lfx.u[class_index * k..(class_index + 1) * k];
        let mut correlation: f64 = class
            .iter()
            .zip(probabilities.iter())
            .map(|(&weight, &probability)| weight as f64 * probability)
            .sum();
        if has_gate {
            let claimed = class.iter().any(|&value| value >= 0.0);
            let maximum = if claimed {
                class
                    .iter()
                    .zip(keep.iter())
                    .filter(|(_, keep)| **keep)
                    .map(|(&value, _)| value as f64)
                    .fold(f64::NEG_INFINITY, f64::max)
            } else {
                0.0
            };
            let maximum = if maximum.is_finite() { maximum } else { 0.0 };
            correlation = gate * correlation + (1.0 - gate) * maximum;
        }
        *bias_value = (lfx.beta as f64 * correlation) as f32;
    }
    Ok(bias)
}

/// Per-row language-fix transform for the sampler's `LogitTransform` hook.
pub struct LangfixTransform<'a> {
    lfx: &'a Langfix,
    hidden: &'a [f32],
    bias: Vec<f32>,
}

impl<'a> LangfixTransform<'a> {
    pub fn new(lfx: &'a Langfix, hidden: &'a [f32]) -> Result<Self, SamplingError> {
        let bias = class_bias(lfx, hidden)?;
        Ok(Self { lfx, hidden, bias })
    }

    pub fn class_bias(&self) -> &[f32] {
        &self.bias
    }
}

impl LogitTransform for LangfixTransform<'_> {
    fn apply(&self, logits: &mut [f32]) -> Result<(), SamplingError> {
        if logits.len() != self.lfx.v {
            return Err(invalid("logits length does not match V"));
        }
        // `new` validated H, table lengths and class indices against this lfx.
        debug_assert_eq!(self.hidden.len(), self.lfx.h);
        for (logit, &class) in logits.iter_mut().zip(self.lfx.class_of_token.iter()) {
            let class = class as usize;
            if class >= self.bias.len() {
                return Err(invalid("token class outside C"));
            }
            *logit += self.bias[class];
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::SamplingParams;
    use crate::sampling::sample;

    fn synthetic(gated: bool) -> Langfix {
        Langfix {
            k: 2,
            h: 2,
            v: 4,
            c: 2,
            beta: 1.0,
            t0: if gated { 0.5 } else { 0.0 },
            t1: if gated { 0.75 } else { 0.0 },
            rho: 0.5,
            langs: vec!["de".into(), "en".into()],
            d: vec![1.0, 0.0, 0.0, 1.0],
            b: vec![0.0, 0.0],
            u: vec![1.0, 0.0, 0.0, 2.0],
            class_of_token: vec![0, 1, 0, 1],
        }
    }

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }

    #[test]
    fn gated_bias_matches_hand_computed_fixture() {
        let lfx = synthetic(true);
        let bias = class_bias(&lfx, &[1.0, 0.0]).unwrap();
        close(bias[0], 0.7514351);
        close(bias[1], 0.49712978);
    }

    #[test]
    fn ungated_bias_uses_probe_correlation_only() {
        let lfx = synthetic(false);
        let bias = class_bias(&lfx, &[1.0, 0.0]).unwrap();
        close(bias[0], 0.7310586);
        close(bias[1], 0.53788286);
    }

    #[test]
    fn transform_adds_bias_by_class_and_rejects_wrong_lengths() {
        let lfx = synthetic(true);
        let transform = LangfixTransform::new(&lfx, &[1.0, 0.0]).unwrap();
        let mut logits = vec![0.0f32; 4];
        transform.apply(&mut logits).unwrap();
        close(logits[0], 0.7514351);
        close(logits[1], 0.49712978);
        close(logits[2], 0.7514351);
        close(logits[3], 0.49712978);

        assert!(LangfixTransform::new(&lfx, &[1.0]).is_err());
        let mut short = vec![0.0f32; 3];
        assert!(transform.apply(&mut short).is_err());
    }

    #[test]
    fn transform_changes_greedy_winner_before_penalties() {
        let lfx = synthetic(true);
        let transform = LangfixTransform::new(&lfx, &[1.0, 0.0]).unwrap();
        let params = SamplingParams::default();
        let logits = [0.4, 0.6, 0.0, 0.0];
        let output = sample(&logits, &params, &[], 0, 0, Some(&transform)).unwrap();
        assert_eq!(output.token, 0);
    }
}
