//! Kausale QSA-Vierergruppen-Auswahl für Qwen4-35B-A3B (`IKV4G401`-kompatibel).
//!
//! Qwen4 besitzt 10 QSA-Schichten (`3, 7, 11, ..., 39`). Bei nullbasierter Position `abs_pos`
//! (einschließlich Query) sind `visible = abs_pos + 1` Positionen sichtbar:
//! - `total_complete_groups = visible / 4` vollständige Vierergruppen (`0..total_complete_groups`)
//! - `tail_tokens = visible % 4` Resttokens (`0..=3`), die `ikarus-kv` ergänzt.
//!
//! Aus den vollständigen Gruppen werden bis zu 512 mit höchstem Score gewählt; `-0.0` und `+0.0`
//! werden vor dem Vergleich zu `+0.0` vereinheitlicht (kleinere Gruppen-ID gewinnt bei Gleichstand).

/// Anzahl Tokens je QSA-Gruppe (passend zu `IKV4G401` mit 2.112 Bytes/Gruppe).
pub const QSA_GROUP_TOKENS: u32 = 4;

/// Maximale Anzahl ausgewählter vollständiger Vierergruppen je Query-Zeile.
pub const QSA_MAX_SELECTED_GROUPS: usize = 512;

/// Neon-3 (R6): Maximale Kontextlänge (identisch zu `ikarus_prefill::MAX_TOKENS`).
pub const QSA_MAX_TOKENS: u32 = 262_144;

/// Neon-3 (R6): Gemeinsamer Fehlervertrag für die QSA-CPU-Referenz (angeglichen an `ikarus_prefill::qsa`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QsaError {
    BadPosition,
    MissingScores { expected: u32, actual: usize },
    NonFinite,
}

impl std::fmt::Display for QsaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::BadPosition => write!(f, "QSA-Position außerhalb 0..{QSA_MAX_TOKENS}"),
            Self::MissingScores { expected, actual } => {
                write!(f, "QSA-Scores zu kurz: erwartet {expected}, erhalten {actual}")
            }
            Self::NonFinite => write!(f, "QSA-Score nicht endlich (NaN/Inf)"),
        }
    }
}

impl std::error::Error for QsaError {}

/// Die zehn QSA-Schichten in Qwen4-35B-A3B (0-basiert).
pub const QSA_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];

/// Prüft, ob `layer_idx` eine QSA-Schicht in Qwen4-35B-A3B ist.
pub const fn is_qsa_layer(layer_idx: usize) -> bool {
    layer_idx < 40 && layer_idx % 4 == 3
}

/// Ergebnis der kausalen Gruppenwahl für eine einzelne Query-Zeile an Position `abs_pos`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaGroupSelection {
    pub abs_pos: u32,
    /// Anzahl vollständiger Vierergruppen in `0..=abs_pos` (`(abs_pos + 1) / 4`).
    pub total_complete_groups: u32,
    /// Ausgewählte absolute Vierergruppen-IDs in deterministischer Rechenreihenfolge
    /// (aufsteigend nach Gruppen-ID für koaleszierten KV-Abruf und Replay-Kompatibilität).
    pub selected_group_ids: Vec<u32>,
    /// Anzahl sichtbarer Resttokens nach der letzten vollständigen Gruppe (`(abs_pos + 1) % 4`, `0..=3`).
    pub tail_tokens: u32,
}

impl QsaGroupSelection {
    /// Gesamtzahl der tatsächlich attendierten KV-Positionen dieser Query-Zeile.
    pub fn attended_positions(&self) -> u32 {
        (self.selected_group_ids.len() as u32) * QSA_GROUP_TOKENS + self.tail_tokens
    }
}

#[inline]
fn canonical_finite_score(s: f32) -> Result<f32, QsaError> {
    // Neon-3 (R6): NaN und ±Inf wie in Prefill-Referenz & topk.cl abweisen; -0.0 == +0.0 vereinheitlichen.
    if !s.is_finite() {
        Err(QsaError::NonFinite)
    } else if s == 0.0 {
        // Vereinheitlicht -0.0 und +0.0, damit Gleichstand deterministisch über die Gruppen-ID bricht (#24).
        Ok(0.0)
    } else {
        Ok(s)
    }
}

/// Kausale CPU-Referenz für die QSA-Vierergruppenwahl einer einzelnen Query-Zeile.
///
/// - Lehnt `abs_pos >= QSA_MAX_TOKENS` mit `Err(QsaError::BadPosition)` ab (wie `ikarus_prefill`).
/// - Bei `complete_groups <= 512` (`abs_pos <= 2050`) werden alle `0..complete_groups` ohne
///   Score-Auswertung gewählt (wie `ikarus_prefill::qsa::Selector` und `topk.cl`).
/// - Bei `complete_groups > 512` (`abs_pos >= 2051`) werden fehlende Scores (`len < complete_groups`)
///   mit `Err(QsaError::MissingScores)` und nicht-endliche Scores (`NaN`/`±Inf`) in `0..complete_groups`
///   mit `Err(QsaError::NonFinite)` abgewiesen — kein stilles Kürzen.
/// - Bei Gleichstand (inkl. `-0.0` vs `+0.0`) gewinnt die kleinere Gruppen-ID; Ausgabe aufsteigend sortiert.
pub fn select_causal_groups(abs_pos: u32, group_scores: &[f32]) -> Result<QsaGroupSelection, QsaError> {
    if abs_pos >= QSA_MAX_TOKENS {
        return Err(QsaError::BadPosition);
    }
    let visible = abs_pos + 1;
    let complete_groups = visible / QSA_GROUP_TOKENS;
    let tail_tokens = visible % QSA_GROUP_TOKENS;
    let needed = complete_groups as usize;

    let selected_group_ids = if needed <= QSA_MAX_SELECTED_GROUPS {
        (0..complete_groups).collect()
    } else {
        if group_scores.len() < needed {
            return Err(QsaError::MissingScores {
                expected: complete_groups,
                actual: group_scores.len(),
            });
        }
        let mut scored: Vec<(u32, f32)> = Vec::with_capacity(needed);
        for (i, &s) in group_scores[..needed].iter().enumerate() {
            scored.push((i as u32, canonical_finite_score(s)?));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut ids: Vec<u32> = scored[..QSA_MAX_SELECTED_GROUPS]
            .iter()
            .map(|&(id, _)| id)
            .collect();
        ids.sort_unstable();
        ids
    };

    Ok(QsaGroupSelection {
        abs_pos,
        total_complete_groups: complete_groups,
        selected_group_ids,
        tail_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsa_layer_predicate_matches_qwen4_table() {
        let detected: Vec<usize> = (0..40).filter(|&l| is_qsa_layer(l)).collect();
        assert_eq!(detected, QSA_LAYERS);
        assert!(!is_qsa_layer(40));
    }

    #[test]
    fn boundary_positions_3_2047_2051_match_prefill_and_kv() {
        // #22 / #23: pos=3 -> visible=4 -> 1 vollständige Gruppe [0], 0 Rest.
        let s3 = select_causal_groups(3, &[1.0, 99.0]).unwrap();
        assert_eq!(s3.total_complete_groups, 1);
        assert_eq!(s3.selected_group_ids, vec![0]);
        assert_eq!(s3.tail_tokens, 0);
        assert_eq!(s3.attended_positions(), 4);

        // pos=2047 -> visible=2048 -> 512 vollständige Gruppen, 0 Rest.
        let scores_2048 = vec![1.0_f32; 600];
        let s2047 = select_causal_groups(2047, &scores_2048).unwrap();
        assert_eq!(s2047.total_complete_groups, 512);
        assert_eq!(s2047.selected_group_ids.len(), 512);
        assert_eq!(s2047.tail_tokens, 0);
        assert_eq!(s2047.attended_positions(), 2048);

        // pos=2051 -> visible=2052 -> 513 vollständige Gruppen, 512 gewählt, 0 Rest = 2048 Positionen.
        let s2051 = select_causal_groups(2051, &scores_2048).unwrap();
        assert_eq!(s2051.total_complete_groups, 513);
        assert_eq!(s2051.selected_group_ids.len(), 512);
        assert_eq!(s2051.tail_tokens, 0);
        assert_eq!(s2051.attended_positions(), 2048);
    }

    #[test]
    fn negative_and_positive_zero_tie_prefers_smaller_group_id() {
        // #24: pos=2052, 513 Scores, IDs 0..512 = -0.0, ID 512 = +0.0 -> muss 0..512 wählen.
        let mut scores = vec![-0.0_f32; 513];
        scores[512] = 0.0_f32;
        let sel = select_causal_groups(2052, &scores).unwrap();
        assert_eq!(sel.total_complete_groups, 513);
        assert_eq!(sel.tail_tokens, 1);
        assert_eq!(sel.selected_group_ids, (0..512_u32).collect::<Vec<_>>());
    }

    #[test]
    fn causal_selection_ignores_future_groups_and_counts_tail() {
        // Position 32.758 -> visible=32.759 -> 8.189 vollständige Gruppen, tail=3.
        let mut scores = vec![0.0_f32; 9_000];
        for g in 0..512 {
            scores[g * 10] = 100.0 + g as f32;
        }
        for slot in &mut scores[8_189..9_000] {
            *slot = f32::NAN; // Zukunft (auch NaN/Inf) darf nicht stören!
        }

        let sel = select_causal_groups(32_758, &scores).unwrap();
        assert_eq!(sel.total_complete_groups, 8_189);
        assert_eq!(sel.tail_tokens, 3);
        assert_eq!(sel.selected_group_ids.len(), 512);
        assert!(sel.selected_group_ids.iter().all(|&id| id < 8_189));
        assert!(sel.selected_group_ids.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(sel.attended_positions(), 512 * 4 + 3);
    }

    #[test]
    fn short_context_selects_all_complete_groups() {
        let scores = vec![1.0_f32; 20];
        let sel = select_causal_groups(17, &scores).unwrap();
        assert_eq!(sel.total_complete_groups, 4);
        assert_eq!(sel.tail_tokens, 2); // visible=18 -> 4*4 + 2
        assert_eq!(sel.selected_group_ids, vec![0, 1, 2, 3]);
        assert_eq!(sel.attended_positions(), 18);
    }

    #[test]
    fn r6_rejects_missing_scores_nonfinite_and_bad_position() {
        // Neon-3 (R6): fehlende Scores bei 513 Gruppen (pos=2051) -> MissingScores statt Kürzung.
        assert_eq!(
            select_causal_groups(2051, &[1.0]),
            Err(QsaError::MissingScores { expected: 513, actual: 1 })
        );
        assert_eq!(
            select_causal_groups(2051, &vec![1.0_f32; 512]),
            Err(QsaError::MissingScores { expected: 513, actual: 512 })
        );
        // 512 Gruppen (pos=2047..2050) brauchen keine Scores (wie Prefill & GPU groups_all).
        for pos in [0u32, 2, 3, 2047, 2048, 2050] {
            let sel = select_causal_groups(pos, &[]).unwrap();
            let expected = (pos + 1) / 4;
            assert_eq!(sel.total_complete_groups, expected);
            assert_eq!(sel.selected_group_ids, (0..expected).collect::<Vec<_>>());
        }
        // NaN, +Inf, -Inf in 0..513 -> NonFinite.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut sc = vec![1.0_f32; 513];
            sc[0] = bad;
            assert_eq!(select_causal_groups(2051, &sc), Err(QsaError::NonFinite));
            let mut sc_last = vec![1.0_f32; 513];
            sc_last[512] = bad;
            assert_eq!(select_causal_groups(2051, &sc_last), Err(QsaError::NonFinite));
        }
        // Grenzpositionen MAX_TOKENS - 1 vs MAX_TOKENS.
        assert_eq!(select_causal_groups(QSA_MAX_TOKENS, &[]), Err(QsaError::BadPosition));
        assert_eq!(select_causal_groups(u32::MAX, &[]), Err(QsaError::BadPosition));
        let max_valid_scores = vec![0.0_f32; (QSA_MAX_TOKENS / 4) as usize];
        let sel_max = select_causal_groups(QSA_MAX_TOKENS - 1, &max_valid_scores).unwrap();
        assert_eq!(sel_max.total_complete_groups, QSA_MAX_TOKENS / 4);
        assert_eq!(sel_max.selected_group_ids, (0..512u32).collect::<Vec<_>>());
    }
}
