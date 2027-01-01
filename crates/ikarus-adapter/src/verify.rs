//! Opt-in verification. Each step has exclusive access to the fixed resident
//! slots. Do not suspend, emit events or change slots inside an open verify.
use super::*;

/// Per-slot adaptive MTP depth controller (mirrors `ikarus_engine::mtp_policy::MtpPolicy`
/// without GPU dependencies). Calibrated for B70 P1/P2/Planar timings and updated live via EMA.
const KMAX: usize = 7;
const DECAY: f64 = 0.95;
const PRIOR_N: f64 = 2.0;
const PRIOR_ACC: f64 = 0.70;
const COST_ALPHA: f64 = 0.15;
const EXPLORE_EVERY: usize = 16;

#[derive(Clone, Debug)]
pub(crate) struct AdaptiveMtp {
    kmax: usize,
    /// Total round cost (ms) for T rows (draft + verify + accept) at index T.
    round_ms: [f64; KMAX + 2],
    ok: [f64; KMAX],
    n: [f64; KMAX],
    zero_rounds: usize,
}

impl AdaptiveMtp {
    pub(crate) fn new(kmax: usize) -> Self {
        let kmax = kmax.clamp(1, KMAX);
        // Measured on the B70 at ecaeb73 (mtp_decode, 1 to 3 drafts); beyond four rows extrapolated.
        let seed = [7.6, 9.7, 11.7, 13.4, 15.3, 17.2, 19.1, 21.0];
        let mut round_ms = [0.0; KMAX + 2];
        for t in 1..=kmax + 1 {
            round_ms[t] = seed[(t - 1).min(seed.len() - 1)];
        }
        Self {
            kmax,
            round_ms,
            ok: [0.0; KMAX],
            n: [0.0; KMAX],
            zero_rounds: 0,
        }
    }

    /// Start from the graph's own round times, by rows. Rows beyond them cost as much as the last step between two.
    pub(crate) fn seeded(mut self, ms: Option<&[f64]>) -> Self {
        if let Some(ms @ [.., a, b]) = ms {
            for t in 1..=self.kmax + 1 {
                self.round_ms[t] = ms.get(t - 1).copied().unwrap_or_else(|| b + (b - a) * (t - ms.len()) as f64);
            }
        }
        self
    }

    fn acc_mean(&self, d: usize) -> f64 {
        let prior = if d == 0 {
            PRIOR_ACC
        } else {
            self.acc_mean(d - 1)
        };
        (self.ok[d] + PRIOR_N * prior) / (self.n[d] + PRIOR_N)
    }

    fn rate(&self, q: &[f64], k: usize) -> f64 {
        let (mut e, mut held) = (1.0, 1.0);
        for &x in &q[..k] {
            held *= x;
            e += held;
        }
        e / self.round_ms[k + 1]
    }

    /// Expected tokens and cost (ms) of one round at the best depth.
    pub(crate) fn best(&self) -> (f64, f64) {
        let q: Vec<f64> = (0..self.kmax).map(|d| self.acc_mean(d)).collect();
        (0..=self.kmax)
            .map(|k| (self.rate(&q, k) * self.round_ms[k + 1], self.round_ms[k + 1]))
            .max_by(|a, b| (a.0 / a.1).total_cmp(&(b.0 / b.1)))
            .unwrap_or((1.0, self.round_ms[1]))
    }

    /// Chance that draft d and all before it are kept.
    fn held(&self, drafts: usize) -> Vec<f64> {
        let mut held = 1.0;
        (0..drafts.min(self.kmax)).map(|d| { held *= self.acc_mean(d); held }).collect()
    }

    pub(crate) fn depth(&mut self) -> usize {
        let q: Vec<f64> = (0..self.kmax).map(|d| self.acc_mean(d)).collect();
        let k = (0..=self.kmax)
            .max_by(|&a, &b| self.rate(&q, a).total_cmp(&self.rate(&q, b)))
            .unwrap_or(1);
        if k == 0 {
            self.zero_rounds += 1;
            if self.zero_rounds.is_multiple_of(EXPLORE_EVERY) {
                return 1;
            }
        } else {
            self.zero_rounds = 0;
        }
        k
    }

    pub(crate) fn observe(&mut self, tested_drafts: usize, accepted: usize, ms: f64) {
        self.observe_with_limit(tested_drafts, accepted, tested_drafts, ms);
    }

    /// Befund 18: berücksichtigt auch vorzeitig abgebrochene Entwürfe (`tested_drafts < limit`),
    /// indem die erste ausgelassene Tiefe als verworfen gezählt wird (ohne `round_ms` zu verfälschen).
    pub(crate) fn observe_with_limit(&mut self, tested_drafts: usize, accepted: usize, limit: usize, ms: f64) {
        for d in 0..KMAX {
            self.ok[d] *= DECAY;
            self.n[d] *= DECAY;
        }
        let stopped_early = tested_drafts < limit && accepted == tested_drafts;
        let seen = (tested_drafts + usize::from(stopped_early)).min(accepted + 1).min(KMAX);
        for d in 0..seen {
            self.n[d] += 1.0;
            if d < accepted {
                self.ok[d] += 1.0;
            }
        }
        let t = tested_drafts + 1;
        if t <= self.kmax + 1 && ms.is_finite() && ms > 0.5 && ms < 2000.0 {
            self.round_ms[t] += COST_ALPHA * (ms - self.round_ms[t]);
        }
    }

    pub(crate) fn observe_t1(&mut self, ms: f64) {
        if ms.is_finite() && ms > 0.5 && ms < 2000.0 {
            self.round_ms[1] += COST_ALPHA * (ms - self.round_ms[1]);
        }
    }
}

/// Exactly two decode rows.
pub(super) fn pair_step(p: &StepPlan) -> bool {
    p.items.len() == 2 && p.items.iter().all(|i| matches!(i.kind, StepKind::Decode { .. }))
}

/// Two requests: MTP round by round, or both rows in one RAW step? Batching two rows saves less than good drafts do.
#[derive(Clone, Debug)]
pub(crate) struct Pair { pub(crate) on: bool, batch_ms: f64, batched: usize }
impl Pair {
    const EXPLORE: usize = 32;
    /// Rounds each slot drafts before its acceptance counts.
    const PROBE: f64 = 5.0;
    /// Drafting must win clearly: Around break-even the estimate is noisy.
    const MARGIN: f64 = 1.08;
    /// `IKARUS_MTP_PAIR=0`: always batch two requests.
    pub(crate) fn new() -> Self {
        // Measured on port 8000: 2 requests batched 184 tok/s.
        Pair { on: std::env::var("IKARUS_MTP_PAIR").map_or(true, |v| v != "0"), batch_ms: 10.9, batched: 0 }
    }
    /// `rounds`: expected tokens and ms of one round per slot. `probing`: too few rounds seen.
    pub(crate) fn drafts(&mut self, rounds: [(f64, f64); 2], probing: bool) -> bool {
        let [a, b] = rounds;
        if probing || (a.0 + b.0) / (a.1 + b.1) > Self::MARGIN * 2.0 / self.batch_ms { self.batched = 0; return true; }
        self.batched += 1;
        // Acceptance is only observed while drafting.
        self.batched.is_multiple_of(Self::EXPLORE)
    }
    pub(crate) fn observe(&mut self, ms: f64) {
        if ms.is_finite() && ms > 0.5 && ms < 2000.0 { self.batch_ms += COST_ALPHA * (ms - self.batch_ms); }
    }
}

/// ms of a joint round by slots (up to 7) and rows (up to 8), drafting included.
pub type Costs = [[f64; 9]; 8];

/// Shares the rows of one joint verification among the slots, or answers with no drafts at all: then the plain batch is faster.
#[derive(Clone, Debug)]
pub(crate) struct Joint {
    pub(crate) on: bool,
    /// Drafts of all slots in one pass as well.
    pub(crate) drafts: bool,
    /// Round cost (ms) by slots and rows. One row per slot is the batch without drafts, the others include drafting.
    ms: Costs,
    /// Where `ms` started.
    seed: Costs,
    /// Rounds since each shape was last timed.
    age: [[usize; Self::ROWS + 1]; Self::SLOTS + 1],
    plain: usize,
}
impl Joint {
    const SLOTS: usize = 7;
    const ROWS: usize = 8;
    /// Acceptance is only observed while drafting.
    const EXPLORE: usize = 16;
    /// A time this many rounds old is stale: it follows the other shapes, and the plain batch is timed again.
    const STALE: usize = 64;
    /// `IKARUS_MTP_GROUP=0`: verify slot by slot, as before.
    pub(crate) fn new() -> Self {
        let on = |name| std::env::var(name).map_or(true, |v| v != "0");
        Joint { on: on("IKARUS_MTP_GROUP"), drafts: on("IKARUS_MTP_GROUP_DRAFT"), ms: Self::seed(), seed: Self::seed(), age: [[0; Self::ROWS + 1]; Self::SLOTS + 1], plain: 0 }
    }
    /// Measured on the B70 (verify_group_check), plus 0.5 ms per draft.
    fn seed() -> Costs {
        [[0.0; 9], [0.0; 9],
         [0.0, 0.0, 11.0, 13.3, 15.1, 18.9, 20.6, 21.8, 23.1],
         [0.0, 0.0, 0.0, 12.8, 15.3, 19.0, 20.8, 22.0, 23.6],
         [0.0, 0.0, 0.0, 0.0, 14.5, 18.5, 20.6, 22.4, 24.0],
         [0.0, 0.0, 0.0, 0.0, 0.0, 16.7, 17.7, 19.2, 21.0],
         [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 17.6, 19.8, 21.2],
         [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 18.3, 21.4]]
    }
    /// Start from the graph's own round costs.
    pub(crate) fn start(&mut self, costs: Costs) { (self.ms, self.seed) = (costs, costs); }
    /// Drafts per slot with the most expected tokens per ms. `keep[i][d]`: chance that draft d of slot i is kept.
    pub(crate) fn depths(&mut self, keep: &[Vec<f64>]) -> Vec<usize> {
        let n = keep.len();
        let mut order: Vec<(f64, usize)> = keep.iter().enumerate().flat_map(|(i, k)| k.iter().map(move |&p| (p, i))).collect();
        // The chance never grows with depth, so the best rows are a prefix in every slot.
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        order.truncate(Self::ROWS - n);
        let (mut tokens, mut best) = (n as f64, (n as f64 / self.ms[n][n], 0));
        for (k, &(p, _)) in order.iter().enumerate() {
            tokens += p;
            let rate = tokens / self.ms[n][n + k + 1];
            if rate > best.0 { best = (rate, k + 1); }
        }
        let mut out = vec![0; n];
        if best.1 == 0 {
            self.plain += 1;
            if self.plain.is_multiple_of(Self::EXPLORE) {
                for (d, k) in out.iter_mut().zip(keep).take(Self::ROWS - n) { *d = k.len().min(1); }
            }
        } else {
            self.plain = 0;
            if self.age[n][n] >= Self::STALE { return out; }
        }
        for &(_, i) in &order[..best.1] { out[i] += 1; }
        out
    }
    pub(crate) fn observe(&mut self, slots: usize, rows: usize, ms: f64) {
        if !(2..=Self::SLOTS).contains(&slots) || !(slots..=Self::ROWS).contains(&rows) || !ms.is_finite() || !(0.5..2000.0).contains(&ms) { return; }
        let seed = self.seed[slots];
        let (line, age) = (&mut self.ms[slots], &mut self.age[slots]);
        for a in age.iter_mut() { *a += 1; }
        age[rows] = 0;
        line[rows] += COST_ALPHA * (ms - line[rows]);
        // A long context slows every shape down. Shapes not tried lately follow slowly, the others keep their own times.
        let scale = line[rows] / seed[rows];
        for r in (slots..=Self::ROWS).filter(|&r| age[r] >= Self::STALE / 2) { line[r] += 0.02 * (seed[r] * scale - line[r]); }
    }
}

/// Rows of a picture carry the top bit (`ikarus_engine::images`). They stand in the history but cannot be drafted.
fn text_part(drafts: &[u32]) -> &[u32] {
    &drafts[..drafts.iter().position(|&id| id >> 31 != 0).unwrap_or(drafts.len())]
}

/// The lookup of this lease, brought up to the confirmed prefix (ordinary ticks since the last use included) and the anchor.
fn confirmed<'a>(
    lookup: &'a mut Option<ikarus_lookup::Lookup>,
    context: usize,
    ids: &[u32],
    position: usize,
    token: u32,
) -> Result<&'a ikarus_lookup::Lookup, &'static str> {
    if lookup.is_none() {
        *lookup = Some(ikarus_lookup::Lookup::new(context).map_err(|_| "lookup context")?);
    }
    let l = lookup.as_mut().unwrap();
    let start = l.confirmed_len();
    l.append(start, ids.get(start..).ok_or("lookup rewind")?)
        .map_err(|_| "lookup prefix")?;
    l.append(position, &[token]).map_err(|_| "lookup anchor")?;
    Ok(l)
}

/// Lengthens the MTP drafts with what followed an earlier repeat of the context, as XeStrata does by default
/// (strata/spec/suffix_drafter.hpp, draft_policy.hpp): only where the repeat agrees with every MTP draft, and only as far
/// as the acceptance seen so far pays for the extra rows.
#[derive(Debug)]
pub(crate) struct LookupChain {
    /// Decayed (accepted, tested) of chained drafts, for short and long repeats.
    seen: [(f64, f64); 2],
}

#[derive(Clone, Copy, Debug)]
struct Chain {
    long: bool,
    /// Drafts ahead of the chained ones.
    mtp: usize,
}

impl LookupChain {
    const LONG: usize = 8;
    /// A row pays when its chance to be kept exceeds its share of the round time (B70: 3 to 4 ms at 80 tokens/s).
    const PAYS: f64 = 0.3;
    /// Exact 16-token match and proven >=90% long-repeat acceptance before skipping GPU MTP drafting.
    const DIRECT_MATCH: usize = 16;
    const DIRECT_MIN_Q: f64 = 0.90;

    pub(crate) fn new() -> Self {
        // Two tokens of prior belief each; long starts below DIRECT_MIN_Q so MTP verifies the first match.
        Self { seen: [(1.2, 2.0), (1.7, 2.0)] }
    }

    /// Take a full long repeat directly from context without running GPU MTP drafting.
    fn take_long(&self, ids: &mut Vec<u32>, p: Option<ikarus_lookup::Proposal<'_>>, min_drafts: usize) -> Option<Chain> {
        let p = p?;
        let (ok, n) = self.seen[1];
        if p.matched < Self::DIRECT_MATCH || p.drafts.len() < min_drafts || ok / n < Self::DIRECT_MIN_Q {
            return None;
        }
        self.extend(ids, Some(p))
    }

    /// `ids`: anchor and MTP drafts.
    fn extend(&self, ids: &mut Vec<u32>, p: Option<ikarus_lookup::Proposal<'_>>) -> Option<Chain> {
        let p = p?;
        let (mtp, long) = (ids.len() - 1, p.matched >= Self::LONG);
        if !p.drafts.starts_with(&ids[1..]) || (mtp == 0 && !long) {
            return None;
        }
        let (ok, n) = self.seen[long as usize];
        let (q, mut held) = (ok / n, 1.0);
        for &t in &p.drafts[mtp..] {
            held *= q;
            if held < Self::PAYS {
                break;
            }
            ids.push(t);
        }
        (ids.len() - 1 > mtp).then_some(Chain { long, mtp })
    }

    fn observe(&mut self, c: Chain, tested: usize, accepted: usize) {
        if accepted < c.mtp {
            return; // no chained draft was reached
        }
        let (ok, n) = &mut self.seen[c.long as usize];
        let hit = accepted - c.mtp;
        let seen = (hit + 1).min(tested - c.mtp);
        for i in 0..seen {
            *ok = *ok * 0.95 + (i < hit) as u8 as f64;
            *n = *n * 0.95 + 1.0;
        }
        // Never settle at zero: a later text may repeat itself.
        *ok = ok.max(0.35 * *n);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftSource {
    Lookup,
    Mtp,
}

/// Implementations must preserve their pre-verify state until accept or abort.
pub trait VerifyGraph {
    fn draft_ids(
        &mut self,
        slot: usize,
        pos: usize,
        anchor: u32,
        count: usize,
    ) -> Result<Vec<u32>, String>;
    fn winners(&mut self, slot: usize, pos: usize, ids: &[u32]) -> Result<Vec<u32>, String>;
    /// Logits of all `rows` of the open windows, in the order they were given to `winners` or `winners_group`.
    fn logits(&mut self, _rows: usize) -> Result<std::borrow::Cow<'_, [f32]>, String> { Err("no verify logits".into()) }
    /// The `MAX_CANDIDATES` highest logits of the same rows, falling, if the graph has them without computing all.
    fn best(&mut self, _rows: usize) -> Option<&[Vec<(u32, f32)>]> { None }
    fn keep_rows(&mut self, slot: usize, rows: usize) -> Result<(), String>;
    fn discard_rows(&mut self, slot: usize) -> Result<(), String>;
    /// Drafts of several slots (slot, position, anchor, count) in one pass, or None without any effect.
    #[allow(clippy::type_complexity)]
    fn draft_group(&mut self, _jobs: &[(usize, usize, u32, usize)]) -> Result<Option<Vec<Vec<u32>>>, String> { Ok(None) }
    /// Noise of the next draw of a slot, None if it draws without. Holds until the next call.
    fn next_noise(&mut self, _slot: usize, _noise: Option<ikarus_sampler::Noise>) {}
    /// Largest number of slots verified in one pass. Zero: only slot by slot.
    fn group_max(&self) -> usize { 0 }
    /// Measured round costs, if they differ from Qwen4's.
    fn group_costs(&self) -> Option<Costs> { None }
    /// Measured round times (ms) of one slot by rows, drafting included, if they differ from Qwen4's. Choosing the depth is then always on.
    fn round_costs(&self) -> Option<&'static [f64]> { None }
    /// Winners of every window (slot, position, anchor and drafts) in one pass, or None without any effect.
    fn winners_group(&mut self, _jobs: &[(usize, usize, &[u32])]) -> Result<Option<Vec<Vec<u32>>>, String> { Ok(None) }
    /// Largest verify window (anchor + drafts) accepted for a single slot.
    fn max_window(&self) -> usize { ikarus_lookup::MAX_DRAFTS + 1 }
    /// Rows to keep per window, in the same order. Nothing may run between the two calls.
    fn keep_group(&mut self, _keep: &[usize]) -> Result<(), String> { Err("no group".into()) }
}

enum VerifyErr {
    /// Fehler vor jeder GPU-Zustandsänderung: Engine bleibt gesund, kein globales Fault.
    PreLaunch(&'static str),
    /// Fehler nach/während GPU-Ausführung: Slot-Zustand unklar, Engine wird gesperrt.
    Fatal(String),
}

impl<G: Graph> Adapter<G> {
    /// Supply a graph with MTP already enabled when selecting that source.
    pub fn with_verification(
        mut self,
        source: DraftSource,
        drafts: usize,
    ) -> Result<Self, &'static str> {
        if !(1..=7).contains(&drafts)
            || self.kv.serial != 0
            || self.kv.ram.limit != 0
            || self.exec.graph.shape().2 < 2
            || self.exec.graph.verifier().is_none()
        {
            return Err(
                "verification needs a fresh resident graph, no offload, >=2 rows and 1..7 drafts",
            );
        }
        if let Some(c) = self.exec.graph.verifier().and_then(|v| v.group_costs()) { self.joint.start(c); self.own_pace = true; }
        self.round_costs = self.exec.graph.verifier().and_then(|v| v.round_costs());
        self.verify = Some((source, drafts));
        Ok(self)
    }

    fn verified_rows(
        &mut self,
        s: &Scheduler,
        p: &StepPlan,
        source: DraftSource,
        depth: usize,
    ) -> Result<Option<Vec<Verified>>, VerifyErr> {
        let adaptive = source == DraftSource::Mtp && depth >= 2;
        let joint = self.joint_step(p);
        let costs = self.round_costs;
        let adaptive = adaptive && (self.mtp_adaptive || costs.is_some() || joint);
        let (graph, kv) = (&mut self.exec.graph, &mut self.kv);
        let mut jobs = Vec::with_capacity(p.items.len());
        let mut remaining = graph.shape().2;
        let round = Instant::now();
        let mut shares = None;
        if joint {
            remaining = remaining.min(Joint::ROWS);
            let mut keep = Vec::with_capacity(p.items.len());
            for item in &p.items {
                let i = kv.index(item.kv.lease).map_err(|_| VerifyErr::PreLaunch("stale verify lease"))?;
                let rows = s.verify_budget(item).ok_or(VerifyErr::PreLaunch("invalid decode window"))?;
                keep.push(kv.slots[i].mtp_policy.get_or_insert_with(|| AdaptiveMtp::new(depth).seeded(costs)).held(rows.saturating_sub(1)));
            }
            shares = Some(self.joint.depths(&keep));
        }
        // Keep batched draft_group active when multiple slots draft together; lookup_chain extends single-slot rounds.
        let mut together = (self.joint.drafts && shares.as_ref().is_some_and(|d| d.iter().filter(|&&d| d > 0).count() > 1))
            .then(Vec::new);
        let mut gpu_touched = false;
        let classify = |touched: bool, msg: &'static str| {
            if touched {
                VerifyErr::Fatal(msg.into())
            } else {
                VerifyErr::PreLaunch(msg)
            }
        };
        // Reserve one anchor per slot before distributing the remaining rows.
        if remaining <= p.items.len() {
            return Ok(None);
        }
        remaining -= p.items.len();
        for (at, item) in p.items.iter().enumerate() {
            let StepKind::Decode { position, token } = item.kind else {
                return Ok(None);
            };
            let idx = kv
                .index(item.kv.lease)
                .map_err(|_| classify(gpu_touched, "stale verify lease"))?;
            let slot = &mut kv.slots[idx];
            let r = slot
                .reservation
                .ok_or_else(|| classify(gpu_touched, "missing verify reservation"))?;
            let rows = s
                .verify_budget(item)
                .ok_or_else(|| classify(gpu_touched, "invalid decode window"))?;
            if rows == 0
                || r.start != position
                || r.lease != item.kv.lease
                || r.len != 1
                || slot.ids.len() != position
                || slot.staged.is_some()
            {
                return Err(classify(gpu_touched, "stale verify position"));
            }
            let target_depth = if let Some(d) = &shares {
                d[at]
            } else if adaptive {
                slot.mtp_policy
                    .get_or_insert_with(|| AdaptiveMtp::new(depth).seeded(costs))
                    .depth()
            } else {
                depth
            };
            let limit = target_depth.min(rows - 1).min(remaining);
            let mut chained = None;
            let mut ids = vec![token];
            let draft_start = Instant::now();
            if limit > 0 {
                if let (Some((_, generated, p, seed)), Some(v)) = (s.sampling_state(item.request_id), graph.verifier()) {
                    let noise = ikarus_sampler::Noise { seed, index: generated.len() as u32, temperature: p.temperature, min_p: p.min_p };
                    v.next_noise(idx, (p.shared_noise && p.temperature > 0.0).then_some(noise));
                }
                match source {
                    DraftSource::Lookup => {
                        let lookup = confirmed(&mut slot.lookup, kv.context, &slot.ids, position, token)
                            .map_err(|e| classify(gpu_touched, e))?;
                        ids.extend_from_slice(text_part(lookup.propose(limit)));
                    }
                    DraftSource::Mtp if together.is_some() => together.as_mut().unwrap().push((idx, position, token, limit)),
                    DraftSource::Mtp => {
                        let max_w = graph.verifier().map_or(ikarus_lookup::MAX_DRAFTS + 1, |v| v.max_window());
                        let room = ikarus_lookup::MAX_DRAFTS.min(max_w.saturating_sub(1)).min(rows - 1).min(remaining);
                        if let Some(c) = &self.lookup_chain {
                            let lookup = confirmed(&mut slot.lookup, kv.context, &slot.ids, position, token)
                                .map_err(|e| classify(gpu_touched, e))?;
                            let prop = lookup.proposal(room)
                                .map(|p| ikarus_lookup::Proposal { drafts: text_part(p.drafts), ..p })
                                .filter(|p| !p.drafts.is_empty());
                            let src = prop.map(|p| p.source);
                            chained = c.take_long(&mut ids, prop, limit);
                            if let (Some(_), Some(s), Some(l)) = (chained, src, slot.lookup.as_mut()) {
                                l.set_cursor(s);
                            }
                        }
                        if chained.is_none() {
                            gpu_touched = true;
                            let drafts = graph
                                .verifier()
                                .ok_or_else(|| VerifyErr::Fatal("no verifier".into()))?
                                .draft_ids(idx, position, token, limit)
                                .map_err(VerifyErr::Fatal)?;
                            // Fewer are fine: the graph may stop at an unsure draft (Flash-Next).
                            if drafts.len() > limit {
                                return Err(VerifyErr::Fatal("invalid MTP draft count".into()));
                            }
                            ids.extend(drafts);
                            if let (Some(c), Some(lookup)) = (&self.lookup_chain, slot.lookup.as_ref()) {
                                let prop = lookup.proposal(room)
                                    .map(|p| ikarus_lookup::Proposal { drafts: text_part(p.drafts), ..p })
                                    .filter(|p| !p.drafts.is_empty());
                                let src = prop.map(|p| p.source);
                                chained = c.extend(&mut ids, prop);
                                if let (Some(_), Some(s), Some(l)) = (chained, src, slot.lookup.as_mut()) {
                                    l.set_cursor(s);
                                }
                            }
                        }
                    }
                }
            }
            let draft_ms = draft_start.elapsed().as_secs_f64() * 1e3;
            remaining -= ids.len() - 1;
            // Befund 18: angefragtes `limit` mitführen, damit unsichere/abgebrochene Entwürfe gelernt werden.
            jobs.push((idx, position, ids, draft_ms, chained, limit));
        }
        // Every slot has been checked, nothing has run yet.
        if let Some(asks) = together.filter(|a| !a.is_empty()) {
            let v = graph.verifier().ok_or_else(|| VerifyErr::Fatal("no verifier".into()))?;
            let start = Instant::now();
            let drafts = match v.draft_group(&asks).map_err(VerifyErr::Fatal)? {
                Some(d) => d,
                None => asks.iter().map(|&(i, pos, anchor, n)| v.draft_ids(i, pos, anchor, n)).collect::<Result<_, _>>().map_err(VerifyErr::Fatal)?,
            };
            if drafts.len() != asks.len() || drafts.iter().zip(&asks).any(|(d, a)| d.len() > a.3) {
                return Err(VerifyErr::Fatal("invalid MTP draft count".into()));
            }
            let ms = start.elapsed().as_secs_f64() * 1e3 / asks.len() as f64;
            for (a, d) in asks.iter().zip(drafts) {
                let job = jobs.iter_mut().find(|j| j.0 == a.0).unwrap();
                job.2.extend(d);
                job.3 = ms;
            }
        }
        if jobs.iter().all(|j| j.2.len() == 1) {
            // Befund 18: Wenn alle Slots 0 Entwürfe liefern, trotzdem abgelehnte Tiefe 0 melden.
            if adaptive || joint {
                for (idx, _, _, _, _, limit) in &jobs {
                    if *limit > 0 {
                        if let Some(pol) = kv.slots[*idx].mtp_policy.as_mut() {
                            pol.observe_with_limit(0, 0, *limit, f64::NAN);
                        }
                    }
                }
            }
            return Ok(None);
        }
        let mut results = Vec::with_capacity(jobs.len());
        if joint {
            let v = graph.verifier().ok_or_else(|| VerifyErr::Fatal("no verifier".into()))?;
            let view: Vec<_> = jobs.iter().map(|j| (j.0, j.1, &j.2[..])).collect();
            if let Some(mut tops) = v.winners_group(&view).map_err(VerifyErr::Fatal)? {
                let rows = view.iter().map(|j| j.2.len()).sum();
                let states = p.items.iter().map(|i| s.sampling_state(i.request_id)).collect::<Option<Vec<_>>>().ok_or_else(|| VerifyErr::Fatal("request missing".into()))?;
                let draws = tops.len() == view.len() && states.iter().any(|x| !sample::raw_top(x.2));
                let few = states.iter().all(|x| sample::raw_top(x.2) || ikarus_sampler::candidate_limit(x.2).is_some());
                if let Some(best) = (draws && few).then(|| v.best(rows)).flatten() {
                    let mut at = 0;
                    for ((j, &x), top) in view.iter().zip(&states).zip(&mut tops) {
                        if !sample::raw_top(x.2) { *top = sample::window(sample::Logits::Best(&best[at..at + j.2.len()]), &j.2[1..], x).map_err(VerifyErr::Fatal)?; }
                        at += j.2.len();
                    }
                } else if draws {
                    let all = v.logits(rows).map_err(VerifyErr::Fatal)?;
                    let n = all.len() / rows;
                    let mut windows = Vec::with_capacity(view.len());
                    let mut at = 0;
                    for (j, &x) in view.iter().zip(&states) { windows.push((&all[at * n..(at + j.2.len()) * n], &j.2[1..], x)); at += j.2.len(); }
                    // One thread per drawing slot, as in the ordinary step.
                    let drawn: Vec<_> = std::thread::scope(|t| {
                        let hs: Vec<_> = windows.iter().map(|&(rows, drafts, x)| (!sample::raw_top(x.2)).then(|| t.spawn(move || sample::window(sample::Logits::Full(rows), drafts, x)))).collect();
                        hs.into_iter().map(|h| h.map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))).collect()
                    });
                    for (top, d) in tops.iter_mut().zip(drawn) { if let Some(d) = d { *top = d.map_err(VerifyErr::Fatal)?; } }
                }
                // Every slot must be valid before the first one advances. After an error the graph stays locked.
                for ((item, job), top) in p.items.iter().zip(&jobs).zip(&tops) {
                    results.push(s.check_winners(item, &job.2[1..], top).ok_or_else(|| VerifyErr::Fatal("invalid target result".into()))?);
                }
                if results.len() != jobs.len() { return Err(VerifyErr::Fatal("incomplete group".into())); }
                v.keep_group(&results.iter().map(Verified::keep).collect::<Vec<_>>()).map_err(VerifyErr::Fatal)?;
                for ((idx, _, mut ids, _, chained, limit), row) in jobs.into_iter().zip(&results) {
                    let (tested, accepted) = (ids.len() - 1, row.keep() - 1);
                    if let (Some(c), Some(chain)) = (&mut self.lookup_chain, chained) { c.observe(chain, tested, accepted); }
                    ids.truncate(row.keep());
                    kv.slots[idx].staged = Some(ids);
                    // The round time says nothing about this slot alone; skip pure lookup-chain rounds.
                    if let (true, Some(pol)) = (limit > 0 && !chained.is_some_and(|ch| ch.mtp == 0), kv.slots[idx].mtp_policy.as_mut()) { pol.observe_with_limit(tested, accepted, limit, f64::NAN); }
                }
                self.joint.observe(results.len(), rows, round.elapsed().as_secs_f64() * 1e3);
                return Ok(Some(results));
            }
        }
        for (item, (idx, pos, mut ids, draft_ms, chained, limit)) in p.items.iter().zip(jobs) {
            // One open verify at a time. Even an unmatched slot gets its
            // actual target token, never another slot's correction.
            let verify_start = Instant::now();
            let v = graph
                .verifier()
                .ok_or_else(|| VerifyErr::Fatal("no verifier".into()))?;
            let mut top = v.winners(idx, pos, &ids).map_err(VerifyErr::Fatal)?;
            let state = s.sampling_state(item.request_id).ok_or_else(|| VerifyErr::Fatal("request missing".into()))?;
            if top.len() == ids.len() && !sample::raw_top(state.2) {
                let few = ikarus_sampler::candidate_limit(state.2).is_some();
                top = match few.then(|| v.best(ids.len())).flatten() {
                    Some(best) => sample::window(sample::Logits::Best(best), &ids[1..], state),
                    None => v.logits(ids.len()).and_then(|rows| sample::window(sample::Logits::Full(&rows), &ids[1..], state)),
                }.map_err(VerifyErr::Fatal)?;
            }
            let Some(row) = s.check_winners(item, &ids[1..], &top) else {
                v.discard_rows(idx).map_err(VerifyErr::Fatal)?;
                return Err(VerifyErr::Fatal("invalid target result".into()));
            };
            let tested_drafts = ids.len().saturating_sub(1);
            if let (Some(c), Some(chain)) = (&mut self.lookup_chain, chained) {
                c.observe(chain, tested_drafts, row.keep() - 1);
            }
            ids.truncate(row.keep());
            kv.slots[idx].staged = Some(ids);
            v.keep_rows(idx, row.keep()).map_err(VerifyErr::Fatal)?;
            if adaptive && limit > 0 && !chained.is_some_and(|ch| ch.mtp == 0) {
                let accepted = row.keep().saturating_sub(1);
                let ms = if tested_drafts > 0 { draft_ms + verify_start.elapsed().as_secs_f64() * 1e3 } else { f64::NAN };
                if let Some(pol) = kv.slots[idx].mtp_policy.as_mut() {
                    pol.observe_with_limit(tested_drafts, accepted, limit, ms);
                }
            }
            results.push(row);
        }
        Ok(Some(results))
    }

    /// Whether drafts of several slots are verified in one pass.
    fn joint_step(&mut self, p: &StepPlan) -> bool {
        matches!(self.verify, Some((DraftSource::Mtp, d)) if d >= 2) && self.joint.on && (self.mtp_adaptive || self.own_pace) && self.exec.batch && self.exec.drafts
            && p.items.len() >= 2 && p.items.iter().all(|i| matches!(i.kind, StepKind::Decode { .. }))
            && self.exec.graph.verifier().is_some_and(|v| p.items.len() <= v.group_max().min(Joint::SLOTS))
    }

    /// After the plain batch of a step that could have drafted.
    pub(super) fn observe_batch(&mut self, p: &StepPlan, ms: f64) {
        if pair_step(p) { self.pair.observe(ms); }
        if self.joint_step(p) { self.joint.observe(p.items.len(), p.items.len(), ms); }
    }

    /// Whether this step runs as one RAW batch although MTP is on.
    pub(super) fn batch_instead(&mut self, p: &StepPlan) -> bool {
        let Some((DraftSource::Mtp, depth)) = self.verify else { return false };
        if !(self.mtp_batch_fallback || self.own_pace) || !self.exec.batch || p.items.len() < 2 || self.joint_step(p) { return false; }
        if !self.pair.on || !self.mtp_adaptive || depth < 2 || !self.exec.drafts || !pair_step(p) { return true; }
        let (mut rounds, mut probing) = ([(0.0, 0.0); 2], false);
        for (r, item) in rounds.iter_mut().zip(&p.items) {
            let Ok(i) = self.kv.index(item.kv.lease) else { return true };
            let policy = self.kv.slots[i].mtp_policy.get_or_insert_with(|| AdaptiveMtp::new(depth).seeded(self.round_costs));
            *r = policy.best();
            probing |= policy.n[0] < Pair::PROBE && policy.zero_rounds == 0;
        }
        !self.pair.drafts(rounds, probing)
    }

    pub(super) fn try_verify(
        &mut self,
        s: &mut Scheduler,
        p: &StepPlan,
        clock: &dyn Clock,
    ) -> Result<bool, SchedulerError> {
        let Some((source, depth)) = self.verify else {
            return Ok(false);
        };
        if !self.exec.drafts
            || p.items
                .iter()
                .any(|i| !matches!(i.kind, StepKind::Decode { .. }))
        {
            return Ok(false);
        }
        let start = Instant::now();
        match self.verified_rows(s, p, source, depth) {
            Ok(None) => Ok(false),
            Ok(Some(rows)) => {
                s.commit_verified(
                    rows,
                    start.elapsed().as_nanos() as u64,
                    &mut self.kv,
                    clock.now(),
                )?;
                Ok(true)
            }
            Err(VerifyErr::PreLaunch(error)) => {
                // Noch keine GPU-Mutation: Step als Backend-Fehler abschließen,
                // ohne `self.exec.failure` zu setzen oder die Engine zu sperren.
                s.commit_step(
                    StepCompletion {
                        step_id: p.step_id,
                        compute: Err(ExecuteError::backend(error)),
                        sampling: None,
                    },
                    &mut self.kv,
                    clock.now(),
                )?;
                Ok(true)
            }
            Err(VerifyErr::Fatal(error)) => {
                self.exec.failure = Some(error);
                // A failed group may already have advanced another slot.
                s.commit_step(
                    StepCompletion {
                        step_id: p.step_id,
                        compute: Err(ExecuteError::fatal("verify failed")),
                        sampling: None,
                    },
                    &mut self.kv,
                    clock.now(),
                )?;
                Err(SchedulerError::EngineFaulted)
            }
        }
    }
}

#[cfg(test)]
mod depth_tests {
    use super::*;

    #[test]
    fn own_round_times_decide_whether_drafting_pays() {
        let nano: &[f64] = &[17.0, 25.0, 31.0, 38.0];
        let run = |hits: usize| {
            let mut p = AdaptiveMtp::new(3).seeded(Some(nano));
            let mut sum = 0;
            for _ in 0..200 {
                let k = p.depth();
                sum += k;
                if k > 0 { p.observe(k, k.min(hits), nano[k]); }
            }
            sum
        };
        assert!(run(0) < 40, "never kept: only probes");
        assert!(run(3) >= 590, "always kept: full depth after the first rounds");
        assert_eq!(AdaptiveMtp::new(5).seeded(Some(nano)).round_ms[6], 52.0);
    }

    /// Befund 18: 0 gelieferte Entwürfe und vorzeitiger Abbruch (`tested < limit`) müssen die nächste Tiefe als verworfen zählen.
    #[test]
    fn observe_with_limit_learns_from_unsure_early_stops() {
        let mut pol = AdaptiveMtp::new(3);
        let before_t1 = pol.round_ms[1];
        // 0 von 3 Entwürfen geliefert -> Tiefe 0 bekommt einen Fehlschlag, round_ms bleibt bei NaN unberührt.
        for _ in 0..30 { pol.observe_with_limit(0, 0, 3, f64::NAN); }
        assert!(pol.n[0] > 5.0 && pol.ok[0] == 0.0, "n0={} ok0={}", pol.n[0], pol.ok[0]);
        assert_eq!(pol.round_ms[1], before_t1);
        assert_eq!(pol.depth(), 0, "nach vielen unsicheren Runden Tiefe 0 wählen");

        // 1 von 3 Entwürfen geliefert und angenommen -> Tiefe 0 gewinnt, Tiefe 1 verliert.
        let mut pol2 = AdaptiveMtp::new(3);
        for _ in 0..30 { pol2.observe_with_limit(1, 1, 3, 20.0); }
        assert!(pol2.ok[0] > 5.0 && pol2.n[1] > 5.0 && pol2.ok[1] == 0.0);
    }
}

#[cfg(test)]
mod chain_tests {
    use super::*;

    #[test]
    fn extends_only_where_the_repeat_agrees_and_pays() {
        let p = |matched| Some(ikarus_lookup::Proposal { source: 9, matched, drafts: &[5, 6, 7, 8, 9] });
        let mut c = LookupChain::new();
        let mut ids = vec![1, 5, 6];
        let chain = c.extend(&mut ids, p(12)).unwrap();
        assert_eq!(ids, [1, 5, 6, 7, 8, 9]);
        assert!(c.extend(&mut vec![1, 5, 7], p(12)).is_none(), "MTP disagrees");
        assert!(c.extend(&mut vec![1], p(4)).is_none(), "short repeat alone");
        assert!(c.extend(&mut vec![1, 5, 6, 7, 8, 9], p(12)).is_none(), "nothing to add");
        for _ in 0..40 { c.observe(chain, 5, 2); }
        let mut ids = vec![1, 5, 6];
        c.extend(&mut ids, p(12));
        assert!(ids.len() <= 4, "rejected chains stay short: {ids:?}");
        for _ in 0..40 { c.observe(chain, 5, 5); }
        let mut ids = vec![1, 5, 6];
        c.extend(&mut ids, p(12));
        assert_eq!(ids.len(), 6);
        c.observe(chain, 5, 1);
    }

    #[test]
    fn nano_window_cap_fills_early_stop_without_exceeding_four() {
        let p = |room: usize| Some(ikarus_lookup::Proposal {
            source: 9,
            matched: 12,
            drafts: &[5, 6, 7, 8, 9][..room.min(5)],
        });
        let c = LookupChain::new();
        // Nano WINDOW=4 -> room = 3: MTP brach nach 1 Entwurf ab -> Lookup füllt bis 3 Entwürfe (4 Zeilen).
        let mut ids = vec![1, 5];
        assert!(c.extend(&mut ids, p(3)).is_some());
        assert_eq!(ids, [1, 5, 6, 7]);
        // MTP lieferte schon 3 Entwürfe (4 Zeilen) -> kein weiterer Entwurf.
        let mut full = vec![1, 5, 6, 7];
        assert!(c.extend(&mut full, p(3)).is_none());
        assert_eq!(full, [1, 5, 6, 7]);
        // MTP brach bei 0 Entwürfen ab, aber langer Kontext-Treffer (matched >= 8) -> bis 3 Entwürfe.
        let mut zero = vec![1];
        assert!(c.extend(&mut zero, p(3)).is_some());
        assert_eq!(zero, [1, 5, 6, 7]);
    }

    #[test]
    fn take_long_skips_mtp_only_for_full_high_confidence_repeats() {
        let full = Some(ikarus_lookup::Proposal { source: 9, matched: 16, drafts: &[5, 6, 7, 8, 9, 10, 11] });
        let short_match = Some(ikarus_lookup::Proposal { source: 9, matched: 12, drafts: &[5, 6, 7, 8, 9, 10, 11] });
        let short_drafts = Some(ikarus_lookup::Proposal { source: 9, matched: 16, drafts: &[5, 6, 7] });
        let mut c = LookupChain::new();
        // Cold start (0.85 < 0.90) does not skip MTP until a long match is confirmed.
        assert!(c.take_long(&mut vec![1], full, 6).is_none());
        let mut warm = vec![1, 5, 6, 7, 8, 9, 10];
        let ext = c.extend(&mut warm, full).unwrap();
        c.observe(ext, 7, 7);
        c.observe(ext, 7, 7);
        // Short match or fewer drafts than MTP limit -> do not skip MTP.
        assert!(c.take_long(&mut vec![1], short_match, 6).is_none());
        assert!(c.take_long(&mut vec![1], short_drafts, 6).is_none());
        // Full 16-token match with proven acceptance -> skip MTP and take all 7 drafts.
        let mut ids = vec![1];
        let chain = c.take_long(&mut ids, full, 6).unwrap();
        assert_eq!(chain.mtp, 0);
        assert_eq!(ids, [1, 5, 6, 7, 8, 9, 10, 11]);
        // After a miss, long acceptance drops below DIRECT_MIN_Q -> fall back to MTP.
        c.observe(chain, 7, 0);
        assert!(c.take_long(&mut vec![1], full, 6).is_none());
    }
}
