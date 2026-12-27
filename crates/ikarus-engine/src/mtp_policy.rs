//! MTP M4: adaptive Tiefe. Nach dem Vorbild von XeStratas `DraftPolicy` (spec/draft_policy.cpp), vereinfacht:
//! - Tiefe K der nächsten Runde aus der mittleren Annahme je Tiefe und den gemessenen Kosten (K = 0: normaler Schritt).
//! - Prüffenster T ≤ K + 1 aus den Wahrscheinlichkeiten der gemachten Entwürfe, kalibriert je Tiefe gegen die
//!   beobachtete Annahme.
//!
//! Ziel jeweils: die meisten erwarteten Token je Millisekunde. Alles Host-Logik, keine Gerätezugriffe.

/// Höchste Tiefe (Entwürfe je Runde).
pub const KMAX: usize = 7;
/// Abklingfaktor je Runde für Annahme und Kalibrierung.
const DECAY: f64 = 0.97;
/// Gewicht der Vorannahmen (in Beobachtungen).
const PRIOR_N: f64 = 3.0;
/// Vorannahme für die erste Tiefe; tiefere erben die gelernte Annahme der Tiefe davor (sonst prüft die Steuerung
/// eine nie versuchte Tiefe nie).
const PRIOR_ACC: f64 = 0.7;
/// Gleitmittel der Kosten.
const COST_ALPHA: f64 = 0.1;
/// Alle so viele Runden mit K = 0 eine Runde mit K = 1 (sonst lernt die Steuerung nie wieder dazu).
const EXPLORE_EVERY: usize = 16;

pub struct MtpPolicy {
    kmax: usize,
    /// Kosten einer Prüfrunde mit T Zeilen (Index T, verify + accept bzw. normaler Schritt für T = 1), ms.
    verify_ms: [f64; KMAX + 2],
    /// Kosten je Draft-Zelle, ms.
    draft_ms: f64,
    /// Je Tiefe d (0 = erster Entwurf): angenommen, erreicht, Summe der Wahrscheinlichkeiten.
    ok: [f64; KMAX],
    n: [f64; KMAX],
    psum: [f64; KMAX],
    zero_rounds: usize,
}

impl MtpPolicy {
    /// `verify_ms[t]` für t = 1 … (Startwerte, gemessen), `draft_ms` je Zelle.
    pub fn new(kmax: usize, verify_ms: &[f64], draft_ms: f64) -> Self {
        let kmax = kmax.clamp(1, KMAX);
        let mut v = [0.0; KMAX + 2];
        for t in 1..=kmax + 1 {
            // Fehlende Größen linear aus den letzten beiden bekannten fortsetzen.
            v[t] = match verify_ms.get(t - 1) {
                Some(&x) => x,
                None => { let (a, b) = (v[t - 2], v[t - 1]); b + (b - a).max(0.0) }
            };
        }
        MtpPolicy { kmax, verify_ms: v, draft_ms, ok: [0.0; KMAX], n: [0.0; KMAX], psum: [0.0; KMAX], zero_rounds: 0 }
    }

    /// Bedingte Annahme in Tiefe d (Entwurf d hält, wenn alle davor hielten), Mittel über die Beobachtungen.
    fn acc_mean(&self, d: usize) -> f64 {
        let prior = if d == 0 { PRIOR_ACC } else { self.acc_mean(d - 1) };
        (self.ok[d] + PRIOR_N * prior) / (self.n[d] + PRIOR_N)
    }

    /// Kalibrierte Annahme eines Entwurfs mit Wahrscheinlichkeit p in Tiefe d.
    fn q(&self, p: f32, d: usize) -> f64 {
        let calib = (self.ok[d] + PRIOR_N * PRIOR_ACC) / (self.psum[d] + PRIOR_N * PRIOR_ACC);
        (p as f64 * calib).clamp(0.0, 1.0)
    }

    /// Erwartete Token je ms bei T Prüfzeilen, Annahmen `q[0..T-1]`, `drafts` gemachte Entwürfe.
    fn rate(&self, q: &[f64], t: usize, drafts: usize) -> f64 {
        let (mut e, mut held) = (1.0, 1.0);
        for &x in &q[..t - 1] { held *= x; e += held; }
        e / (drafts as f64 * self.draft_ms + self.verify_ms[t])
    }

    /// Tiefe K (0 … kmax) für die nächste Runde.
    pub fn depth(&mut self) -> usize {
        let q: Vec<f64> = (0..self.kmax).map(|d| self.acc_mean(d)).collect();
        let k = (0..=self.kmax).max_by(|&a, &b| self.rate(&q, a + 1, a).total_cmp(&self.rate(&q, b + 1, b))).unwrap();
        if k == 0 {
            self.zero_rounds += 1;
            if self.zero_rounds.is_multiple_of(EXPLORE_EVERY) { return 1; }
        }
        k
    }

    /// Prüffenster T (1 … probs.len() + 1) für die gemachten Entwürfe mit ihren Wahrscheinlichkeiten.
    pub fn window(&self, probs: &[f32]) -> usize {
        let q: Vec<f64> = probs.iter().enumerate().map(|(d, &p)| self.q(p, d)).collect();
        (1..=probs.len() + 1).max_by(|&a, &b| self.rate(&q, a, probs.len()).total_cmp(&self.rate(&q, b, probs.len()))).unwrap()
    }

    /// Nach der Runde: T Prüfzeilen, `accepted` angenommene Entwürfe, Wahrscheinlichkeiten der geprüften Entwürfe,
    /// gemessene Zeiten (Prüfrunde, Draft je Zelle, falls Entwürfe gemacht wurden).
    pub fn observe(&mut self, probs: &[f32], t: usize, accepted: usize, round_ms: f64, draft_cell_ms: Option<f64>) {
        for d in 0..KMAX { self.ok[d] *= DECAY; self.n[d] *= DECAY; self.psum[d] *= DECAY; }
        // Geprüft ist Entwurf d, wenn d < T − 1 und alle davor hielten.
        for d in 0..t.saturating_sub(1).min(accepted + 1) {
            self.n[d] += 1.0;
            self.psum[d] += probs.get(d).copied().unwrap_or(0.0) as f64;
            if d < accepted { self.ok[d] += 1.0; }
        }
        if t <= self.kmax + 1 { self.verify_ms[t] += COST_ALPHA * (round_ms - self.verify_ms[t]); }
        if let Some(c) = draft_cell_ms { self.draft_ms += COST_ALPHA * (c - self.draft_ms); }
    }

    /// Mittlere bedingte Annahme je Tiefe (Bericht).
    pub fn acceptance(&self) -> Vec<f64> { (0..self.kmax).map(|d| self.acc_mean(d)).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;
    const V: [f64; 4] = [8.7, 11.9, 13.0, 14.4];

    #[test]
    fn hohe_annahme_tiefer_niedrige_flach() {
        let mut p = MtpPolicy::new(5, &V, 0.67);
        for _ in 0..60 { p.observe(&[0.95, 0.95, 0.95, 0.95, 0.95], 6, 5, 16.0, Some(0.67)); }
        assert!(p.depth() >= 3, "Tiefe {}", p.depth());
        let mut p = MtpPolicy::new(5, &V, 0.67);
        for _ in 0..60 { p.observe(&[0.3], 2, 0, 11.9, Some(0.67)); }
        assert_eq!(p.depth(), 0);
    }

    #[test]
    fn fenster_schneidet_unsichere_entwuerfe_ab() {
        let p = MtpPolicy::new(3, &V, 0.67);
        assert_eq!(p.window(&[0.99, 0.98, 0.97]), 4);
        assert_eq!(p.window(&[0.99, 0.02, 0.9]), 2);
        assert_eq!(p.window(&[0.01, 0.9, 0.9]), 1);
    }

    #[test]
    fn erkundung_bei_null() {
        let mut p = MtpPolicy::new(3, &V, 0.67);
        for _ in 0..60 { p.observe(&[0.1], 2, 0, 11.9, Some(0.67)); }
        let ks: Vec<usize> = (0..EXPLORE_EVERY).map(|_| p.depth()).collect();
        assert_eq!(ks.iter().filter(|&&k| k == 1).count(), 1);
    }
}
