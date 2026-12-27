use super::*;
// Raw argmax is valid only when sampling cannot change the winner.
pub(super) fn raw_top(p: &SamplingSpec) -> bool {
    p.temperature == 0.0
        && !p.logprobs
        && (p.penalty_last_n == 0
            || (p.presence_penalty == 0.0
                && p.frequency_penalty == 0.0
                && p.repetition_penalty == 1.0))
}
/// One draw. `generated` holds everything after the prompt, so its length is the index of the draw: a row of a verify window
/// and the ordinary step at the same place give the same token.
pub(super) fn draw(logits: &[f32], p: &SamplingSpec, prompt: &[u32], generated: &[u32], seed: u64) -> Result<ikarus_sampler::SampleOutput, SampleError> {
    let n = p.penalty_last_n;
    let tail = &generated[generated.len().saturating_sub(n)..];
    let mut history = prompt[prompt.len().saturating_sub(n - tail.len())..].to_vec();
    // Rows of a picture are no tokens of the vocabulary, penalties do not apply to them.
    history.retain(|&id| id >> 31 == 0);
    history.extend_from_slice(tail);
    ikarus_sampler::sample(logits, p, &history, seed, generated.len() as u32, None).map_err(|_| SampleError::InvalidLogits)
}
/// The same draw from the highest logits of a row, falling. Valid if `candidate_limit` knows these parameters.
pub(super) fn draw_near(best: &[(u32, f32)], p: &SamplingSpec, generated: usize, seed: u64) -> Result<ikarus_sampler::SampleOutput, SampleError> {
    let n = ikarus_sampler::candidate_limit(p).ok_or(SampleError::InvalidLogits)?;
    ikarus_sampler::sample_from_candidates(&best[..n.min(best.len())], p, seed, generated as u32).map_err(|_| SampleError::InvalidLogits)
}
/// Rows of a verify window.
#[derive(Clone, Copy)]
pub(super) enum Logits<'a> { Full(&'a [f32]), Best(&'a [Vec<(u32, f32)>]) }
/// Tokens of a verify window: row i is drawn after the output so far and the first i drafts. Rows behind the first mismatch
/// never happened, they are filled with zero.
pub(super) fn window(rows: Logits, drafts: &[u32], (prompt, generated, p, seed): (&[u32], &[u32], &SamplingSpec, u64)) -> Result<Vec<u32>, String> {
    let n = drafts.len() + 1;
    let len = match rows { Logits::Full(r) => r.len(), Logits::Best(r) => r.len() };
    if len == 0 || !len.is_multiple_of(n) { return Err("verify logits missing".into()); }
    let mut seen = generated.to_vec();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let token = match rows {
            Logits::Full(r) => draw(&r[i * (len / n)..][..len / n], p, prompt, &seen, seed),
            Logits::Best(r) => draw_near(&r[i], p, seen.len(), seed),
        }.map_err(|e| format!("{e:?}"))?.token;
        out.push(token);
        if drafts.get(i) != Some(&token) { break; }
        seen.push(token);
    }
    out.resize(n, 0);
    Ok(out)
}
pub(super) struct Pick<'a, G>(pub &'a Executor<G>);
/// Lesesicht auf die Ausgabezeilen eines Schritts, zwischen Fäden teilbar (`Graph` selbst ist es nicht).
struct Rows<'a> {
    rows: &'a HashMap<u64, Output>,
}
impl Rows<'_> {
    fn one(&self, step: StepId, i: &SampleItem) -> Result<SampleResult, SampleError> {
        let o = self
            .rows
            .get(&i.logits.0)
            .filter(|o| {
                (o.step, o.item, o.request, o.pos) == (step, i.item_id, i.request_id, i.position)
            })
            .ok_or(SampleError::InvalidLogits)?;
        let generated = &i.history.generated;
        let (token, logprob) = match &o.row {
            Selection::Top(id) => {
                if !raw_top(&i.params) {
                    return Err(SampleError::InvalidLogits);
                }
                (*id, None)
            }
            Selection::Best(best) => {
                let pick = draw_near(best, &i.params, generated.len(), i.seed)?;
                (pick.token, pick.logprob)
            }
            Selection::Full(row) => {
                debug_assert_eq!(generated.len(), i.generated_index as usize);
                let pick = draw(&row.logits, &i.params, &i.history.prompt, generated, i.seed)?;
                (pick.token, pick.logprob)
            }
        };
        let disposition = if i.stop.eos_tokens.contains(&token) {
            TokenDisposition::Stop {
                reason: StopReason::Eos,
                emit: false,
            }
        } else if i.stop.stop_sequences.iter().any(|s| {
            s.split_last()
                .is_some_and(|(t, rest)| *t == token && generated.ends_with(rest))
        }) {
            TokenDisposition::Stop {
                reason: StopReason::StopSequence,
                emit: false,
            }
        } else {
            TokenDisposition::Continue
        };
        Ok(SampleResult::Token {
            token,
            logprob,
            disposition,
        })
    }
}
impl Rows<'_> {
    fn all(&self, step: StepId, items: &[SampleItem]) -> Vec<SampleResultEntry> {
        let one = |i: &SampleItem| SampleResultEntry {
            item_id: i.item_id,
            result: self.one(step, i),
        };
        // Jede Zeile hängt nur von eigenen Logits, Verlauf und Seed ab: ein Faden je Zeile, Reihenfolge wie im Batch.
        let full = |i: &SampleItem| {
            self.rows.get(&i.logits.0).is_some_and(|o| matches!(o.row, Selection::Full(_)))
        };
        match items.split_first() {
            Some((first, rest)) if !rest.is_empty() && items.iter().any(full) => {
                std::thread::scope(|t| {
                    let one = &one;
                    let hs: Vec<_> = rest.iter().map(|i| t.spawn(move || one(i))).collect();
                    let mut v = vec![one(first)];
                    v.extend(hs.into_iter().map(|h| {
                        h.join().unwrap_or_else(|p| std::panic::resume_unwind(p))
                    }));
                    v
                })
            }
            _ => items.iter().map(one).collect(),
        }
    }
}
impl<G: Graph> SamplerPort for Pick<'_, G> {
    fn sample(&mut self, b: &SampleBatch) -> Result<SampleOutcome, SampleError> {
        let now = Instant::now();
        let view = Rows {
            rows: &self.0.rows,
        };
        let items = view.all(b.step_id, &b.items);
        Ok(SampleOutcome {
            step_id: b.step_id,
            items,
            sample_ns: now.elapsed().as_nanos() as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    const N: usize = 248_320;

    /// Acht volle Zeilen: gleiche Token wie einzeln, in Batchreihenfolge, und auf mehreren Fäden.
    #[test]
    fn eight_rows_match_single_rows_and_run_in_parallel() {
        let mut rows = HashMap::new();
        for r in 0..8u64 {
            let mut x = r + 1;
            let logits = (0..N).map(|_| {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                (x % 20_000) as f32 / 1000.0 - 10.0
            }).collect();
            let hidden = (0..2048).map(|i| ((i as u64 * 31 + r) % 17) as f32 / 17.0 - 0.5).collect();
            rows.insert(r, Output { step: 1, item: r, request: r, pos: 9, row: Selection::Full(Row { logits, hidden }) });
        }
        let item = |r: u64| SampleItem {
            item_id: r, request_id: r, logits: LogitsHandle(r), position: 9,
            params: Arc::new(SamplingSpec { temperature: if r % 2 == 0 { 0.0 } else { 0.8 }, ..Default::default() }),
            stop: Arc::new(StopPolicy::default()),
            history: TokenHistoryView { prompt: vec![1, 2, 3].into(), generated: vec![4].into() },
            seed: 77 + r, generated_index: 1,
        };
        let items: Vec<_> = (0..8).map(item).collect();
        let view = Rows { rows: &rows };
        let t = Instant::now();
        let single: Vec<_> = items.iter().map(|i| view.one(1, i)).collect();
        let serial = t.elapsed();
        let t = Instant::now();
        let batch = view.all(1, &items);
        eprintln!("seriell {serial:?}, gemeinsam {:?}", t.elapsed());
        assert!(single.iter().all(|r| r.is_ok()));
        assert_eq!(format!("{single:?}"), format!("{:?}", batch.iter().map(|e| &e.result).collect::<Vec<_>>()));
        assert_eq!(batch.iter().map(|e| e.item_id).collect::<Vec<_>>(), items.iter().map(|i| i.item_id).collect::<Vec<_>>());
    }
}
