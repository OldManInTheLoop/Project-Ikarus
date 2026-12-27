use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::error::SamplingError;
use crate::params::SamplingParams;
use crate::rng::{Noise, SamplingRng};

/// Maximale Kandidatenzahl des GPU-Kandidatenpfads (#553).
pub const MAX_CANDIDATES: usize = 64;

/// Liefert die exakte obere Kandidatenzahl `k` für den GPU-Kandidatenpfad,
/// wenn der bestehende CPU-Sampler mit genau diese Kandidaten bitgleich zum
/// vollen Vokabular wählt: positive Temperatur, keine aktiven Strafen
/// (unabhängig von der Historie) und `min_positive(top_k, candidate_cap)`
/// zwischen 1 und [`MAX_CANDIDATES`]. Sonst `None` (voller Pfad).
pub fn candidate_limit(params: &SamplingParams) -> Option<usize> {
    params.validate().ok()?;
    if params.temperature <= 0.0 {
        return None;
    }
    let penalties_active = params.penalty_last_n > 0
        && (params.presence_penalty != 0.0
            || params.frequency_penalty != 0.0
            || params.repetition_penalty != 1.0);
    if penalties_active {
        return None;
    }
    let limit = match (params.top_k, params.candidate_cap) {
        (0, 0) => return None,
        (0, cap) => cap,
        (top_k, 0) => top_k,
        (top_k, cap) => top_k.min(cap),
    };
    if limit == 0 || limit > MAX_CANDIDATES {
        None
    } else {
        Some(limit)
    }
}

/// Optional pre-sampling logit transformation, e.g. the language-fix bias.
///
/// The transform runs before penalties and filters. The sampler core does not
/// load model or language-fix files; the owner of that data supplies an
/// implementation at the integration boundary.
pub trait LogitTransform {
    fn apply(&self, logits: &mut [f32]) -> Result<(), SamplingError>;
}

/// Result of sampling one token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleOutput {
    pub token: u32,
    /// Present only when requested, the sampled token is non-greedy, and a final
    /// normalized distribution exists. Greedy sampling returns `None` in this
    /// core; the logprob contract for temperature zero is still open (D3).
    pub logprob: Option<f32>,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    token: u32,
    logit: f32,
}

/// Max-heap ordering whose root is the worst retained candidate: lower logit,
/// then larger token id. This lets us keep the best `limit` candidates in one
/// scan without allocating a full-vocabulary candidate vector.
#[derive(Debug, Clone, Copy)]
struct HeapCandidate(Candidate);

impl PartialEq for HeapCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapCandidate {}

impl PartialOrd for HeapCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .logit
            .total_cmp(&self.0.logit)
            .then_with(|| self.0.token.cmp(&other.0.token))
    }
}

fn validate_logits(logits: &[f32]) -> Result<(), SamplingError> {
    if logits.is_empty() {
        return Err(SamplingError::EmptyLogits);
    }
    for (index, &value) in logits.iter().enumerate() {
        if value.is_nan() || value == f32::INFINITY {
            return Err(SamplingError::NonFiniteLogit { index });
        }
    }
    Ok(())
}

fn apply_penalties(
    logits: &mut [f32],
    history: &[u32],
    params: &SamplingParams,
) -> Result<(), SamplingError> {
    let window_len = params.penalty_last_n;
    let apply_rep = params.repetition_penalty != 1.0;
    let apply_pres = params.presence_penalty != 0.0;
    let apply_freq = params.frequency_penalty != 0.0;
    if window_len == 0 || history.is_empty() || !(apply_rep || apply_pres || apply_freq) {
        return Ok(());
    }

    let start = history.len().saturating_sub(window_len);
    let mut window = history[start..].to_vec();
    window.sort_unstable();
    let vocab = logits.len();

    let mut i = 0;
    while i < window.len() {
        let token = window[i];
        let mut j = i + 1;
        while j < window.len() && window[j] == token {
            j += 1;
        }
        let count = (j - i) as f32;
        let index = token as usize;
        if index >= vocab {
            return Err(SamplingError::HistoryTokenOutOfRange { token });
        }

        let mut value = logits[index];
        if apply_rep {
            value = if value <= 0.0 {
                value * params.repetition_penalty
            } else {
                value / params.repetition_penalty
            };
        }
        if apply_freq {
            value -= count * params.frequency_penalty;
        }
        if apply_pres {
            value -= params.presence_penalty;
        }
        logits[index] = value;
        i = j;
    }
    Ok(())
}

fn penalties_active(params: &SamplingParams, history: &[u32]) -> bool {
    params.penalty_last_n > 0
        && !history.is_empty()
        && (params.repetition_penalty != 1.0
            || params.presence_penalty != 0.0
            || params.frequency_penalty != 0.0)
}

fn prepare<'a>(
    logits: &'a [f32],
    params: &SamplingParams,
    history: &[u32],
    transform: Option<&dyn LogitTransform>,
) -> Result<Cow<'a, [f32]>, SamplingError> {
    params.validate()?;

    let mut work: Option<Vec<f32>> = None;
    if let Some(transform) = transform {
        // The transform contract expects a finite row to operate on. The
        // transformed result is validated by the selection/greedy stage.
        validate_logits(logits)?;
        let mut copy = logits.to_vec();
        transform.apply(&mut copy)?;
        work = Some(copy);
    }
    if penalties_active(params, history) {
        let copy = work.get_or_insert_with(|| logits.to_vec());
        apply_penalties(copy, history, params)?;
    }
    Ok(match work {
        Some(copy) => Cow::Owned(copy),
        None => Cow::Borrowed(logits),
    })
}

/// Returns candidates after penalties, top-k, top-p and min-p, but before
/// temperature. Order is deterministic: logit descending, token id ascending.
fn filtered_candidates(
    logits: &[f32],
    params: &SamplingParams,
) -> Result<Vec<Candidate>, SamplingError> {
    let (candidates, _) = select_candidates(logits, params)?;
    filter_selected(candidates, params)
}

fn filter_selected(
    mut candidates: Vec<Candidate>,
    params: &SamplingParams,
) -> Result<Vec<Candidate>, SamplingError> {
    if candidates.is_empty() {
        return Err(SamplingError::NoFiniteLogits);
    }

    let by_score = |a: &Candidate, b: &Candidate| {
        b.logit
            .total_cmp(&a.logit)
            .then_with(|| a.token.cmp(&b.token))
    };
    candidates.sort_unstable_by(by_score);

    if params.top_p < 1.0 {
        let max_logit = candidates[0].logit as f64;
        let weights: Vec<f64> = candidates
            .iter()
            .map(|candidate| (candidate.logit as f64 - max_logit).exp())
            .collect();
        let sum: f64 = weights.iter().sum();
        if !sum.is_finite() || sum <= 0.0 {
            return Err(SamplingError::EmptyDistribution);
        }
        let mut cumulative = 0.0;
        let mut keep = 0;
        for (index, weight) in weights.iter().enumerate() {
            cumulative += *weight / sum;
            keep = index + 1;
            if cumulative >= params.top_p as f64 {
                break;
            }
        }
        candidates.truncate(keep.max(1));
    }

    if params.min_p > 0.0 {
        let max_logit = candidates[0].logit as f64;
        candidates
            .retain(|candidate| (candidate.logit as f64 - max_logit).exp() >= params.min_p as f64);
        if candidates.is_empty() {
            return Err(SamplingError::EmptyDistribution);
        }
    }

    Ok(candidates)
}

/// Validate the row and select the candidate universe for the non-greedy path.
/// Returns the candidates and whether the row contained at least one finite
/// logit. `NaN` and `+inf` fail closed; `-inf` is a masked token.
///
/// The candidate cap is applied after penalties and before the filters. A cap
/// of zero keeps the exact full finite vocabulary; `top_k` can only narrow the
/// selected set further.
fn select_candidates(
    logits: &[f32],
    params: &SamplingParams,
) -> Result<(Vec<Candidate>, bool), SamplingError> {
    if logits.is_empty() {
        return Err(SamplingError::EmptyLogits);
    }
    let cap = params.candidate_cap;
    let limit = if params.top_k > 0 {
        if cap > 0 {
            params.top_k.min(cap)
        } else {
            params.top_k
        }
    } else if cap > 0 {
        cap
    } else {
        usize::MAX
    };

    let mut any_finite = false;
    let candidates = if limit >= logits.len() {
        let mut all = Vec::new();
        for (token, &logit) in logits.iter().enumerate() {
            let Some(candidate) = checked_candidate(token, logit)? else {
                continue;
            };
            any_finite = true;
            all.push(candidate);
        }
        all
    } else {
        let mut heap: BinaryHeap<HeapCandidate> = BinaryHeap::with_capacity(limit);
        for (block, row) in logits.chunks(SCAN_BLOCK).enumerate() {
            // Ids ascend, so an equal logit never replaces a retained candidate.
            if heap.len() == limit && none_above(row, heap.peek().expect("limit > 0").0.logit) {
                continue;
            }
            for (offset, &logit) in row.iter().enumerate() {
                let token = block * SCAN_BLOCK + offset;
                let Some(candidate) = checked_candidate(token, logit)? else {
                    continue;
                };
                any_finite = true;
                if heap.len() < limit {
                    heap.push(HeapCandidate(candidate));
                    continue;
                }
                let worst = heap.peek().expect("heap is non-empty").0;
                if logit > worst.logit {
                    heap.pop();
                    heap.push(HeapCandidate(candidate));
                }
            }
        }
        heap.into_iter().map(|entry| entry.0).collect()
    };
    Ok((candidates, any_finite))
}

fn checked_candidate(token: usize, logit: f32) -> Result<Option<Candidate>, SamplingError> {
    if logit.is_nan() || logit == f32::INFINITY {
        Err(SamplingError::NonFiniteLogit { index: token })
    } else if logit.is_finite() {
        Ok(Some(Candidate {
            token: token as u32,
            // total_cmp distinguishes signed zeros, while numeric cutoff and
            // greedy comparisons tie them. Canonicalize only the score copy.
            logit: if logit == 0.0 { 0.0 } else { logit },
        }))
    } else {
        Ok(None)
    }
}

const SCAN_BLOCK: usize = 64;

/// Branch-free so that it vectorises. False for NaN and `+inf`, which then reach
/// the exact scalar checks. `-inf` is masked and may be skipped.
#[inline]
fn none_above(row: &[f32], bound: f32) -> bool {
    row.iter().fold(true, |ok, &value| ok & (value <= bound))
}

fn greedy_checked(logits: &[f32]) -> Result<u32, SamplingError> {
    if logits.is_empty() {
        return Err(SamplingError::EmptyLogits);
    }
    let mut best = None;
    let mut best_logit = f32::NEG_INFINITY;
    for (block, row) in logits.chunks(SCAN_BLOCK).enumerate() {
        if none_above(row, best_logit) {
            continue;
        }
        for (offset, &value) in row.iter().enumerate() {
            let index = block * SCAN_BLOCK + offset;
            if value.is_nan() || value == f32::INFINITY {
                return Err(SamplingError::NonFiniteLogit { index });
            }
            if value.is_finite() && value > best_logit {
                best_logit = value;
                best = Some(index as u32);
            }
        }
    }
    best.ok_or(SamplingError::NoFiniteLogits)
}

fn sample_candidates(
    candidates: &[Candidate],
    params: &SamplingParams,
    seed: u64,
    generated_index: u32,
) -> Result<SampleOutput, SamplingError> {
    let max_logit = candidates[0].logit as f64;
    let inverse_temperature = 1.0 / params.temperature as f64;
    let weights: Vec<f64> = candidates
        .iter()
        .map(|candidate| ((candidate.logit as f64 - max_logit) * inverse_temperature).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(SamplingError::EmptyDistribution);
    }

    let mut chosen = candidates.len() - 1;
    if params.shared_noise {
        let noise = Noise { seed, index: generated_index, temperature: params.temperature, min_p: params.min_p };
        let winner = noise.pick(candidates.iter().map(|c| (c.token, c.logit))).map(|w| w.0);
        chosen = candidates.iter().position(|c| Some(c.token) == winner).unwrap_or(0);
    } else {
        let draw = SamplingRng::for_token(seed, generated_index).next_unit_f64();
        let mut cumulative = 0.0;
        for (index, weight) in weights.iter().enumerate() {
            cumulative += *weight / sum;
            chosen = index;
            if draw < cumulative {
                break;
            }
        }
    }
    let probability = weights[chosen] / sum;
    let logprob = if params.logprobs {
        Some(probability.ln() as f32)
    } else {
        None
    };
    Ok(SampleOutput {
        token: candidates[chosen].token,
        logprob,
    })
}

/// Sample one token from a logits row.
///
/// The chain is `transform/penalties -> top_k -> top_p -> min_p -> temperature -> pick`.
/// `history` is the committed context (prompt plus already accepted generated
/// tokens); only its last `penalty_last_n` tokens are inspected. This function
/// has no global state and does not mutate the caller's logits. The random draw
/// is derived from `(seed, generated_index)`, so identical inputs produce
/// identical outputs regardless of batching or other requests.
///
/// A temperature of `0.0` selects the argmax after transform and penalties,
/// with the smallest token id as deterministic tie-break, without consuming a
/// random draw. Non-finite logits (`NaN`, `+inf`) are rejected; `-inf` is
/// treated as a masked token.
pub fn sample(
    logits: &[f32],
    params: &SamplingParams,
    history: &[u32],
    seed: u64,
    generated_index: u32,
    transform: Option<&dyn LogitTransform>,
) -> Result<SampleOutput, SamplingError> {
    params.validate()?;

    // Common case: no transform and no penalty history. Validate and select in
    // one pass instead of a separate validation scan plus candidate scan.
    if transform.is_none() && !penalties_active(params, history) {
        if params.temperature == 0.0 {
            return Ok(SampleOutput {
                token: greedy_checked(logits)?,
                logprob: None,
            });
        }
        let (candidates, any_finite) = select_candidates(logits, params)?;
        if !any_finite {
            return Err(SamplingError::NoFiniteLogits);
        }
        let candidates = filter_selected(candidates, params)?;
        return sample_candidates(&candidates, params, seed, generated_index);
    }

    let work = prepare(logits, params, history, transform)?;

    if params.temperature == 0.0 {
        return Ok(SampleOutput {
            token: greedy_checked(&work)?,
            logprob: None,
        });
    }

    let candidates = filtered_candidates(&work, params)?;
    sample_candidates(&candidates, params, seed, generated_index)
}

/// Sample one token from a sparse candidate list (globale Token-ID, roher
/// FP32-Logit), wie sie der GPU-Kandidatenpfad liefert.
///
/// Der Aufrufer garantiert, dass die Liste für diese Parameter genau die
/// [`candidate_limit`] besten finiten Logits des vollen Vokabulars enthält
/// (bei Gleichstand nach token-ID aufsteigend, `-inf` nicht enthalten) und
/// dass kein Logit-Transform (z. B. Langfix) aktiv ist. Die Reihenfolge der
/// Liste ist egal; der Kern sortiert mit derselben Gleichstandsregel wie
/// [`sample`], filtert `top_p`/`min_p` und zieht mit demselben
/// `(seed, generated_index)`. `top_k`/`candidate_cap` sind bereits durch die
/// Kandidatenauswahl des Aufrufers abgedeckt; `logprob` bezieht sich wie im
/// vollen Pfad auf die gefilterte Kandidatenverteilung.
pub fn sample_from_candidates(
    candidates: &[(u32, f32)],
    params: &SamplingParams,
    seed: u64,
    generated_index: u32,
) -> Result<SampleOutput, SamplingError> {
    params.validate()?;
    let limit = candidate_limit(params).ok_or(SamplingError::InvalidParameter("candidate_limit"))?;
    if candidates.is_empty() {
        return Err(SamplingError::EmptyLogits);
    }
    if candidates.len() > limit {
        return Err(SamplingError::InvalidParameter("candidate_count"));
    }
    let mut tokens: Vec<u32> = candidates.iter().map(|&(token, _)| token).collect();
    tokens.sort_unstable();
    if tokens.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(SamplingError::InvalidParameter("candidate_duplicate"));
    }
    let mut selected = Vec::with_capacity(candidates.len());
    for (index, &(token, logit)) in candidates.iter().enumerate() {
        if let Some(candidate) = checked_candidate(token as usize, logit).map_err(|_| {
            SamplingError::NonFiniteLogit { index }
        })? {
            selected.push(candidate);
        }
    }
    if selected.is_empty() {
        return Err(SamplingError::NoFiniteLogits);
    }
    let selected = filter_selected(selected, params)?;
    sample_candidates(&selected, params, seed, generated_index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filtering_params(temperature: f32) -> SamplingParams {
        SamplingParams {
            temperature,
            ..SamplingParams::default()
        }
    }

    /// Drawing with shared noise follows the softmax, and a slightly different draft mostly names the same token.
    #[test]
    fn shared_noise_keeps_the_distribution() {
        let p = SamplingParams { temperature: 0.8, min_p: 0.01, shared_noise: true, ..Default::default() };
        let (row, near) = ([2.0f32, 1.5, 0.3, -1.0, -9.0], [1.8f32, 1.6, 0.5, -1.2, -9.0]);
        let (mut seen, mut hits, n) = ([0f64; 5], 0, 200_000);
        for i in 0..n {
            let t = sample(&row, &p, &[], 11, i, None).unwrap().token;
            seen[t as usize] += 1.0 / n as f64;
            let noise = Noise { seed: 11, index: i, temperature: 0.8, min_p: 0.01 };
            hits += (noise.draft(&near, &[0, 1, 2, 3, 4]).unwrap().0 == t) as u32;
        }
        let w: Vec<f64> = row[..4].iter().map(|v| (*v as f64 / 0.8).exp()).collect();
        for (s, w) in seen.iter().zip(w.iter().map(|v| v / w.iter().sum::<f64>()).chain([0.0])) { assert!((s - w).abs() < 0.005, "{s} {w}"); }
        assert!(hits as f64 / n as f64 > 0.85);
    }

    #[test]
    fn greedy_uses_argmax_and_smallest_id_on_tie() {
        let params = filtering_params(0.0);
        let output = sample(&[1.0, 3.0, 3.0, 0.0], &params, &[], 7, 0, None).unwrap();
        assert_eq!(output.token, 1);
        assert_eq!(output.logprob, None);
    }

    #[test]
    fn top_p_fixture_keeps_three_candidates_before_temperature() {
        let params = SamplingParams {
            temperature: 0.5,
            top_p: 0.9,
            ..SamplingParams::default()
        };
        let work = prepare(&[4.0, 3.0, 2.0, 0.0], &params, &[], None).unwrap();
        let candidates = filtered_candidates(&work, &params).unwrap();
        let tokens: Vec<u32> = candidates.iter().map(|c| c.token).collect();
        assert_eq!(tokens, vec![0, 1, 2]);
    }

    /// The block scan must select what a full sort selects, including ties, masks,
    /// signed zeros and the position of the first invalid value.
    #[test]
    fn block_scan_matches_full_sort_and_reports_first_error() {
        let mut rng = SamplingRng::from_seed(9);
        for case in 0..400u32 {
            let len = 1 + (rng.next_u64() % 400) as usize;
            let mut row: Vec<f32> = (0..len)
                .map(|_| match rng.next_u64() % 12 {
                    0 => f32::NEG_INFINITY,
                    1 => -0.0,
                    2 => 0.0,
                    x => (x as f32 - 7.0) * if case % 2 == 0 { 1.0 } else { rng.next_unit_f32() },
                })
                .collect();
            let mut sorted: Vec<(u32, f32)> =
                row.iter().copied().enumerate().filter(|x| x.1.is_finite()).map(|(i, v)| (i as u32, v)).collect();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
            let top_k = 1 + (rng.next_u64() % 70) as usize;
            let p = SamplingParams { top_k, candidate_cap: 0, temperature: 1.0, ..Default::default() };
            if let Some(first) = sorted.first() {
                assert_eq!(greedy_checked(&row).unwrap(), first.0);
                let got: Vec<u32> = filtered_candidates(&row, &p).unwrap().iter().map(|c| c.token).collect();
                let want: Vec<u32> = sorted.iter().take(top_k).map(|x| x.0).collect();
                assert_eq!(got, want);
            } else {
                assert_eq!(greedy_checked(&row), Err(SamplingError::NoFiniteLogits));
            }
            let index = (rng.next_u64() % len as u64) as usize;
            row[index] = if case % 3 == 0 { f32::NAN } else { f32::INFINITY };
            let error = SamplingError::NonFiniteLogit { index };
            assert_eq!(greedy_checked(&row), Err(error.clone()));
            assert_eq!(select_candidates(&row, &p).err(), Some(error));
        }
    }

    #[test]
    fn top_k_keeps_largest_logits_with_id_tie_break() {
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 2,
            ..SamplingParams::default()
        };
        let work = prepare(&[1.0, 4.0, 4.0, 2.0], &params, &[], None).unwrap();
        let candidates = filtered_candidates(&work, &params).unwrap();
        let tokens: Vec<u32> = candidates.iter().map(|c| c.token).collect();
        assert_eq!(tokens, vec![1, 2]);
    }

    #[test]
    fn candidate_cap_selects_highest_logits_and_zero_is_full_vocab() {
        let capped = SamplingParams {
            temperature: 1.0,
            candidate_cap: 2,
            ..SamplingParams::default()
        };
        let work = prepare(&[1.0, 4.0, 3.0, 2.0], &capped, &[], None).unwrap();
        let candidates = filtered_candidates(&work, &capped).unwrap();
        let tokens: Vec<u32> = candidates.iter().map(|c| c.token).collect();
        assert_eq!(tokens, vec![1, 2]);

        let exact = SamplingParams {
            temperature: 1.0,
            candidate_cap: 0,
            ..SamplingParams::default()
        };
        let work = prepare(&[1.0, 4.0, 3.0, 2.0], &exact, &[], None).unwrap();
        assert_eq!(filtered_candidates(&work, &exact).unwrap().len(), 4);
    }

    #[test]
    fn min_p_filters_relative_to_maximum() {
        let params = SamplingParams {
            temperature: 1.0,
            min_p: 0.2,
            ..SamplingParams::default()
        };
        let work = prepare(&[3.0, 2.0, 1.0], &params, &[], None).unwrap();
        let candidates = filtered_candidates(&work, &params).unwrap();
        let tokens: Vec<u32> = candidates.iter().map(|c| c.token).collect();
        assert_eq!(tokens, vec![0, 1]);
    }

    #[test]
    fn penalties_follow_llama_order_and_window_counts() {
        let mut logits = vec![1.0, 2.0, -1.0, 0.5];
        let params = SamplingParams {
            presence_penalty: 1.0,
            frequency_penalty: 0.5,
            repetition_penalty: 2.0,
            penalty_last_n: 2,
            ..SamplingParams::default()
        };
        apply_penalties(&mut logits, &[1, 1], &params).unwrap();
        assert_eq!(logits[1], -1.0);
        assert_eq!(logits[0], 1.0);
    }

    #[test]
    fn penalties_apply_repetition_to_negative_logits_by_multiplication() {
        let mut logits = vec![-2.0];
        let params = SamplingParams {
            repetition_penalty: 2.0,
            penalty_last_n: 1,
            ..SamplingParams::default()
        };
        apply_penalties(&mut logits, &[0], &params).unwrap();
        assert_eq!(logits[0], -4.0);
    }

    #[test]
    fn penalties_only_inspect_last_window() {
        let mut logits = vec![0.0, 0.0, 0.0];
        let params = SamplingParams {
            frequency_penalty: 1.0,
            penalty_last_n: 2,
            ..SamplingParams::default()
        };
        apply_penalties(&mut logits, &[0, 1, 2, 2], &params).unwrap();
        assert_eq!(logits[0], 0.0);
        assert_eq!(logits[1], 0.0);
        assert_eq!(logits[2], -2.0);
    }

    #[test]
    fn penalties_reject_history_outside_vocabulary() {
        let mut logits = vec![0.0, 0.0];
        let params = SamplingParams {
            presence_penalty: 1.0,
            penalty_last_n: 4,
            ..SamplingParams::default()
        };
        let error = apply_penalties(&mut logits, &[2], &params).unwrap_err();
        assert_eq!(error, SamplingError::HistoryTokenOutOfRange { token: 2 });
    }

    #[test]
    fn validation_rejects_bad_parameters() {
        let mut params = SamplingParams::default();
        params.top_p = 0.0;
        assert!(params.validate().is_err());
        params = SamplingParams::default();
        params.repetition_penalty = 0.0;
        assert!(params.validate().is_err());
        params = SamplingParams::default();
        params.temperature = -1.0;
        assert!(params.validate().is_err());
        params = SamplingParams::default();
        params.presence_penalty = f32::NAN;
        assert!(params.validate().is_err());
    }

    #[test]
    fn logits_errors_are_fail_closed() {
        let params = SamplingParams::default();
        assert_eq!(
            sample(&[], &params, &[], 1, 0, None).unwrap_err(),
            SamplingError::EmptyLogits
        );
        assert_eq!(
            sample(&[1.0, f32::NAN], &params, &[], 1, 0, None).unwrap_err(),
            SamplingError::NonFiniteLogit { index: 1 }
        );
        assert_eq!(
            sample(
                &[f32::NEG_INFINITY, f32::NEG_INFINITY],
                &params,
                &[],
                1,
                0,
                None
            )
            .unwrap_err(),
            SamplingError::NoFiniteLogits
        );
    }

    #[test]
    fn logprob_is_present_for_non_greedy_and_matches_normalized_distribution() {
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            logprobs: true,
            ..SamplingParams::default()
        };
        let output = sample(&[0.0, 1.0], &params, &[], 9, 3, None).unwrap();
        assert_eq!(output.token, 1);
        let logprob = output.logprob.unwrap();
        assert!((logprob - 0.0).abs() < 1e-6);
    }

    #[test]
    fn sampling_is_deterministic_for_seed_and_index_and_batch_independent() {
        let params = SamplingParams {
            temperature: 1.0,
            ..SamplingParams::default()
        };
        let logits = [0.1, 0.2, 0.3, 0.4];
        let _ = sample(&logits, &params, &[], 1234, 5, None).unwrap();
        let a = sample(&logits, &params, &[], 1234, 5, None).unwrap();
        let b = sample(&logits, &params, &[], 1234, 5, None).unwrap();
        assert_eq!(a, b);
    }

    struct Bias;
    impl LogitTransform for Bias {
        fn apply(&self, logits: &mut [f32]) -> Result<(), SamplingError> {
            logits[0] += 10.0;
            Ok(())
        }
    }

    #[test]
    fn transform_runs_before_penalties_and_greedy_selection() {
        let params = SamplingParams::default();
        let output = sample(&[0.0, 5.0], &params, &[], 0, 0, Some(&Bias)).unwrap();
        assert_eq!(output.token, 0);
    }

    #[test]
    fn candidate_limit_matches_gpu_eligibility() {
        let mut p = SamplingParams {
            temperature: 1.0,
            ..SamplingParams::default()
        };
        assert_eq!(candidate_limit(&p), Some(64));
        p.top_k = 20;
        assert_eq!(candidate_limit(&p), Some(20));
        p.candidate_cap = 0;
        assert_eq!(candidate_limit(&p), Some(20));
        p.top_k = 0;
        assert_eq!(candidate_limit(&p), None);
        p.top_k = 128;
        p.candidate_cap = 128;
        assert_eq!(candidate_limit(&p), None);
        p.candidate_cap = 64;
        assert_eq!(candidate_limit(&p), Some(64));
        p.temperature = 0.0;
        assert_eq!(candidate_limit(&p), None);
        p.temperature = 1.0;
        p.penalty_last_n = 4;
        p.presence_penalty = 0.1;
        assert_eq!(candidate_limit(&p), None);
        p.penalty_last_n = 0;
        assert_eq!(candidate_limit(&p), Some(64));
        p.penalty_last_n = 4;
        p.presence_penalty = 0.0;
        assert_eq!(candidate_limit(&p), Some(64));
    }

    fn top_candidates(logits: &[f32], limit: usize) -> Vec<(u32, f32)> {
        let mut all: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|&(_, v)| v.is_finite())
            .map(|(t, &v)| (t as u32, v))
            .collect();
        all.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0))
        });
        all.truncate(limit);
        all
    }

    #[test]
    fn sparse_candidates_are_bit_identical_to_full_sampling() {
        let mut logits = vec![-2.0f32; 128];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin() * 3.0;
        }
        logits[7] = f32::NEG_INFINITY;
        logits[11] = 0.0;
        logits[12] = -0.0;
        let configs = [
            SamplingParams {
                temperature: 0.7,
                logprobs: true,
                ..SamplingParams::default()
            },
            SamplingParams {
                temperature: 1.3,
                top_k: 20,
                candidate_cap: 64,
                logprobs: true,
                ..SamplingParams::default()
            },
            SamplingParams {
                temperature: 0.9,
                top_k: 32,
                candidate_cap: 0,
                top_p: 0.9,
                min_p: 0.01,
                logprobs: true,
                ..SamplingParams::default()
            },
            SamplingParams {
                temperature: 1.0,
                top_k: 7,
                candidate_cap: 64,
                top_p: 0.5,
                ..SamplingParams::default()
            },
        ];
        for params in configs {
            let limit = candidate_limit(&params).unwrap();
            let candidates = top_candidates(&logits, limit);
            for seed in [0u64, 1, 7, 0xdead_beef] {
                for index in 0u32..8 {
                    let full = sample(&logits, &params, &[], seed, index, None).unwrap();
                    let sparse =
                        sample_from_candidates(&candidates, &params, seed, index).unwrap();
                    assert_eq!(full, sparse, "params={params:?} seed={seed} index={index}");
                }
            }
        }
    }

    #[test]
    fn sparse_candidates_validate_shape_and_bounds() {
        let params = SamplingParams {
            temperature: 1.0,
            ..SamplingParams::default()
        };
        assert_eq!(
            sample_from_candidates(&[], &params, 1, 0).unwrap_err(),
            SamplingError::EmptyLogits
        );
        assert_eq!(
            sample_from_candidates(
                &[(0, 1.0), (0, 2.0)],
                &params,
                1,
                0
            )
            .unwrap_err(),
            SamplingError::InvalidParameter("candidate_duplicate")
        );
        assert_eq!(
            sample_from_candidates(&[(0, f32::NAN)], &params, 1, 0).unwrap_err(),
            SamplingError::NonFiniteLogit { index: 0 }
        );
        assert_eq!(
            sample_from_candidates(&[(0, f32::NEG_INFINITY)], &params, 1, 0).unwrap_err(),
            SamplingError::NoFiniteLogits
        );
        let mut full = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            candidate_cap: 0,
            ..SamplingParams::default()
        };
        assert_eq!(
            sample_from_candidates(&[(0, 1.0)], &full, 1, 0).unwrap_err(),
            SamplingError::InvalidParameter("candidate_limit")
        );
        full.temperature = 0.0;
        assert_eq!(
            sample_from_candidates(&[(0, 1.0)], &full, 1, 0).unwrap_err(),
            SamplingError::InvalidParameter("candidate_limit")
        );
        let too_many: Vec<(u32, f32)> = (0..65).map(|t| (t, t as f32)).collect();
        assert_eq!(
            sample_from_candidates(&too_many, &params, 1, 0).unwrap_err(),
            SamplingError::InvalidParameter("candidate_count")
        );
    }
}

#[test]
fn signed_zero_order_is_numeric_for_heap_sort_and_supplied_candidates() {
    for row in [[-0., 0.], [0., -0.]] {
        for k in [1, 2] {
            let p = SamplingParams {
                temperature: 1.,
                top_p: 0.4,
                top_k: k,
                logprobs: true,
                ..Default::default()
            };
            let pick = sample(&row, &p, &[], 1, 0, None).unwrap();
            assert_eq!(pick.token, 0);
            assert_eq!(pick.logprob, Some(0.));
            assert_eq!(
                sample(&[row[0], row[1], -1.], &p, &[], 1, 0, None).unwrap(),
                pick
            );
            if k == 2 {
                let reversed = [(1, row[1]), (0, row[0])];
                assert_eq!(sample_from_candidates(&reversed, &p, 1, 0).unwrap(), pick);
                // An exact tie at the cutoff must evict ID 1, even if ID 0 has negative zero.
                let (kept, _) = select_candidates(&[row[0], row[1], 1.], &p).unwrap();
                assert!(kept.iter().any(|c| c.token == 0));
            }
        }
        assert_eq!(
            sample(&row, &SamplingParams::default(), &[], 1, 0, None)
                .unwrap()
                .token,
            0
        );
    }
}
