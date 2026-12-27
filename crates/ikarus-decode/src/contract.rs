//! Typisierte Schnittstellen zwischen `ikarus-decode` und Loader, Prefill, KV, Scheduler und Sampler.

/// Eindeutige Sequenzgeneration zur kausalen Zuordnung zwischen Prefill, KV und Decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SeqGen {
    pub seq_id: u64,
    pub generation: u64,
}

/// Alle 12 quantisierten/BF16-Gewichtstypen der Qwen4-35B-A3B IQ3_XXS GGUF-Quelle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgufQuantType {
    Q5K,
    Iq4Xs,
    Q4K,
    Q6K,
    Q8_0,
    Bf16,
    Iq3S,
    Iq2S,
    Iq2Xs,
    Iq2Xxs,
    Iq1M,
    Iq3Xxs,
    F32,
}

impl GgufQuantType {
    pub const ALL: [Self; 12] = [
        Self::Q5K,
        Self::Iq4Xs,
        Self::Q4K,
        Self::Q6K,
        Self::Q8_0,
        Self::Bf16,
        Self::Iq3S,
        Self::Iq2S,
        Self::Iq2Xs,
        Self::Iq2Xxs,
        Self::Iq1M,
        Self::Iq3Xxs,
    ];
}

/// Verlustfreie Layout-IDs für den GPU-Reorder im Lader (`LOADER-001 #12`).
/// Alle Layouts erhalten die GGUF-Gewichte mathematisch bitgleich ohne Umquantisierung.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecodeLayoutId {
    /// Unverändertes GGUF-Rohlayout (z. B. BF16-Matrizen).
    RawGguf,
    /// Struktur-of-Arrays pro 64-Byte-Cachelinie: Skalen/Mins getrennt von den Quant-Nutzdaten,
    /// damit SG16-Lanes auf Xe2 vollständig koalesziert ohne Bankkonflikte laden.
    SoaSuperblock64B,
    /// Experten-Blöcke pro Experte zusammenhängend und 64-Byte-ausgerichtet für Streaming-GEMV
    /// (Minimierung von TLB- und Cacheline-Streuung bei 8/256 aktiven Experten).
    ExpertContiguous64B,
}

/// Vom Decode-Kern beim Lader angeforderte verlustfreie Speicheranordnung je GGUF-Typ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLayoutRequest {
    pub quant_type: GgufQuantType,
    pub layout: DecodeLayoutId,
    pub alignment_bytes: usize,
}

/// Liefert die verbindlichen Decode-Layout-Anforderungen an `ikarus-loader`.
pub fn decode_layout_requests() -> [DecodeLayoutRequest; 12] {
    use DecodeLayoutId::*;
    use GgufQuantType::*;
    [
        DecodeLayoutRequest { quant_type: Q5K, layout: SoaSuperblock64B, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Iq4Xs, layout: SoaSuperblock64B, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Q4K, layout: SoaSuperblock64B, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Q6K, layout: SoaSuperblock64B, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Q8_0, layout: SoaSuperblock64B, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Bf16, layout: RawGguf, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Iq3S, layout: ExpertContiguous64B, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Iq2S, layout: ExpertContiguous64B, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Iq2Xs, layout: ExpertContiguous64B, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Iq2Xxs, layout: ExpertContiguous64B, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Iq1M, layout: ExpertContiguous64B, alignment_bytes: 64 },
        DecodeLayoutRequest { quant_type: Iq3Xxs, layout: ExpertContiguous64B, alignment_bytes: 64 },
    ]
}

/// O(1)-Rollback-Zustand eines aktiven Decode-Slots (für regulären Schritt und MTP-Verify).
/// Der GDN-Zustand wird im Neubau strikt in FP32 geführt (kein FP16-Rundungsdrift).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotRollbackState {
    pub seq_gen: SeqGen,
    /// Bestätigte absolute Token-Position (nächstes zu schreibendes Token).
    pub confirmed_pos: u32,
    /// Ring-Index im FP32-GDN-Zustandspool dieses Slots.
    pub gdn_fp32_ring_idx: u8,
    /// Letzte drei Token-IDs für den PLE-n-Gramm-Lookup (n=3).
    pub ple_prev_tokens: [u32; 3],
}

impl SlotRollbackState {
    /// Erzeugt den Anfangszustand nach Übergabe von `ikarus-prefill`.
    pub fn from_prefill_handoff(
        seq_gen: SeqGen,
        confirmed_prefix_len: u32,
        gdn_fp32_ring_idx: u8,
        ple_prev_tokens: [u32; 3],
    ) -> Self {
        Self {
            seq_gen,
            confirmed_pos: confirmed_prefix_len,
            gdn_fp32_ring_idx,
            ple_prev_tokens,
        }
    }

    /// Fortschreiben um `accepted` Tokens nach einem Decode- oder Verify-Schritt.
    pub fn advance(&mut self, accepted_tokens: &[u32], next_ring_idx: u8) {
        for &tok in accepted_tokens {
            self.ple_prev_tokens[0] = self.ple_prev_tokens[1];
            self.ple_prev_tokens[1] = self.ple_prev_tokens[2];
            self.ple_prev_tokens[2] = tok;
        }
        self.confirmed_pos = self.confirmed_pos.saturating_add(accepted_tokens.len() as u32);
        self.gdn_fp32_ring_idx = next_ring_idx;
    }
}

/// Eingabe für einen einzelnen Slot in einem Decode-/Verify-Batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeSlotStep {
    pub slot_id: usize,
    pub seq_gen: SeqGen,
    /// Absolute Position des ersten Tokens in `token_ids`.
    pub start_pos: u32,
    /// 1 Token bei regulärem Decode, `K + 1` Tokens bei spekulativer Verifikation.
    pub token_ids: Vec<u32>,
}

/// Validierter Batch-Auftrag des Schedulers an den Decode-Kern (`B1..B8`, optional Verify).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeBatch {
    slots: Vec<DecodeSlotStep>,
    total_rows: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    EmptyBatch,
    BatchTooLarge { got: usize, max: usize },
    DuplicateSlot(usize),
    EmptySlotTokens(usize),
    TooManyVerifyRows { got: usize, max: usize },
    ContextOverflow { slot_id: usize, end_pos: u32, max_ctx: u32 },
}

impl DecodeBatch {
    pub fn new(
        slots: Vec<DecodeSlotStep>,
        max_batch: usize,
        max_total_rows: usize,
        max_ctx: u32,
    ) -> Result<Self, DecodeError> {
        if slots.is_empty() {
            return Err(DecodeError::EmptyBatch);
        }
        if slots.len() > max_batch {
            return Err(DecodeError::BatchTooLarge {
                got: slots.len(),
                max: max_batch,
            });
        }
        let mut seen = Vec::with_capacity(slots.len());
        let mut total_rows = 0usize;
        for s in &slots {
            if seen.contains(&s.slot_id) {
                return Err(DecodeError::DuplicateSlot(s.slot_id));
            }
            seen.push(s.slot_id);
            if s.token_ids.is_empty() {
                return Err(DecodeError::EmptySlotTokens(s.slot_id));
            }
            let end_pos = s.start_pos.saturating_add(s.token_ids.len() as u32);
            if end_pos > max_ctx {
                return Err(DecodeError::ContextOverflow {
                    slot_id: s.slot_id,
                    end_pos,
                    max_ctx,
                });
            }
            total_rows += s.token_ids.len();
        }
        if total_rows > max_total_rows {
            return Err(DecodeError::TooManyVerifyRows {
                got: total_rows,
                max: max_total_rows,
            });
        }
        Ok(Self { slots, total_rows })
    }

    pub fn slots(&self) -> &[DecodeSlotStep] {
        &self.slots
    }

    pub fn total_rows(&self) -> usize {
        self.total_rows
    }

    /// True, wenn alle Slots exakt 1 Token vorrücken (reiner B1..B8-Decode ohne Verify).
    pub fn is_plain_decode(&self) -> bool {
        self.slots.iter().all(|s| s.token_ids.len() == 1)
    }
}

/// Ergebnis-Deskriptor je Slot nach einem Decode-/Verify-Schritt (Übergabe an `ikarus-sampler`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeSlotOutput {
    pub slot_id: usize,
    pub seq_gen: SeqGen,
    /// Offset der ersten Logit-Zeile dieses Slots im flachen Logit-Puffer (`row * vocab_size`).
    pub logit_row_offset: usize,
    pub n_rows: usize,
    pub new_pos: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeStepOutput {
    pub slots: Vec<DecodeSlotOutput>,
    pub total_rows: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_requests_cover_all_12_quant_types_aligned_64b() {
        let reqs = decode_layout_requests();
        assert_eq!(reqs.len(), GgufQuantType::ALL.len());
        for ty in GgufQuantType::ALL {
            let r = reqs.iter().find(|r| r.quant_type == ty).expect("missing quant type");
            assert_eq!(r.alignment_bytes, 64);
        }
    }

    #[test]
    fn decode_batch_validates_slots_rows_and_context() {
        let g0 = SeqGen { seq_id: 1, generation: 1 };
        let g1 = SeqGen { seq_id: 2, generation: 1 };

        assert_eq!(
            DecodeBatch::new(vec![], 8, 64, 262_144),
            Err(DecodeError::EmptyBatch)
        );
        assert_eq!(
            DecodeBatch::new(
                vec![
                    DecodeSlotStep { slot_id: 0, seq_gen: g0, start_pos: 10, token_ids: vec![42] },
                    DecodeSlotStep { slot_id: 0, seq_gen: g1, start_pos: 20, token_ids: vec![43] },
                ],
                8,
                64,
                262_144,
            ),
            Err(DecodeError::DuplicateSlot(0))
        );
        assert_eq!(
            DecodeBatch::new(
                vec![DecodeSlotStep { slot_id: 1, seq_gen: g0, start_pos: 262_144, token_ids: vec![7] }],
                8,
                64,
                262_144,
            ),
            Err(DecodeError::ContextOverflow {
                slot_id: 1,
                end_pos: 262_145,
                max_ctx: 262_144,
            })
        );

        let ok = DecodeBatch::new(
            vec![
                DecodeSlotStep { slot_id: 0, seq_gen: g0, start_pos: 32_758, token_ids: vec![100] },
                DecodeSlotStep { slot_id: 1, seq_gen: g1, start_pos: 512, token_ids: vec![200, 201, 202] },
            ],
            8,
            64,
            262_144,
        )
        .unwrap();
        assert_eq!(ok.total_rows(), 4);
        assert!(!ok.is_plain_decode());
    }

    #[test]
    fn rollback_state_advances_and_restores_exact_snapshot() {
        let g = SeqGen { seq_id: 7, generation: 2 };
        let base = SlotRollbackState::from_prefill_handoff(g, 1024, 3, [10, 20, 30]);
        let mut live = base;
        live.advance(&[40, 50], 5);
        assert_eq!(live.confirmed_pos, 1026);
        assert_eq!(live.gdn_fp32_ring_idx, 5);
        assert_eq!(live.ple_prev_tokens, [30, 40, 50]);

        // Exakter O(1)-Rollback bei Verifikationsabbruch:
        live = base;
        assert_eq!(live.confirmed_pos, 1024);
        assert_eq!(live.gdn_fp32_ring_idx, 3);
        assert_eq!(live.ple_prev_tokens, [10, 20, 30]);
    }
}
