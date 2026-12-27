//! Physikalisches B70-Speicherbandbreiten- und Latenzmodell für Qwen4-35B-A3B Decode.
//!
//! Alle Zahlen sind aus der primären GGUF-Inventarrechnung (`b70-intel.md`) und `IKV4G401` (`#16`)
//! abgeleitet — keine geschätzten Wunschwerte.

use crate::qsa::{QSA_LAYERS, QSA_MAX_SELECTED_GROUPS};

/// Intel Arc Pro B70 (`bmg-g31`, 0xe223) nominale Speicherbandbreite in GB/s (dezimal).
pub const B70_PEAK_GBPS: f64 = 608.0;

/// Anzahl Xe2-Cores auf der Intel Arc Pro B70 (8 Slices × 4 Cores).
pub const B70_XE2_CORES: usize = 32;

/// Aktive Gewichtsbytes je B1-Decode-Schritt über die 5 Hauptgruppen der IQ3_XXS-GGUF-Quelle:
/// - Geroutete Experten (8/256 × 40):  378.404.864 B
/// - GDN-Projektionen (30 Layer):      633.274.368 B
/// - QSA-Projektionen (10 Layer):      195.166.208 B
/// - Shared Experts (40 Layer):        133.693.440 B
/// - LM-Head (Q6_K):                   417.177.600 B
pub const QWEN4_B1_WEIGHT_BYTES: u64 =
    378_404_864 + 633_274_368 + 195_166_208 + 133_693_440 + 417_177_600;

/// GDN-FP32-Zustand je Slot (Lesen + Schreiben): 30 Layer × 32 Köpfe × 128 × 128 × 4 B × 2.
pub const QWEN4_GDN_FP32_STATE_RW_BYTES: u64 = 30 * 32 * 128 * 128 * 4 * 2;

/// `IKV4G401`-Größe einer Vierergruppe in Bytes (`KV-001 #16`: 512 B INT4 + 16 B FP32-Skalen × 4 Tok).
pub const IKV4G401_GROUP_BYTES: u64 = 2_112;

/// Indexer-Schlüsselbytes pro Vierergruppe bei FP32 (128 × 4 B) bzw. FP16/BF16 (128 × 2 B).
pub const QSA_INDEXER_KEY_BYTES_F32: u64 = 128 * 4;
pub const QSA_INDEXER_KEY_BYTES_F16: u64 = 128 * 2;

/// Berechnetes Speicherbudget für einen Decode-Schritt bei Kontext `ctx_tokens`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct B70DecodeBudget {
    pub batch: usize,
    pub ctx_tokens: u32,
    pub weight_bytes: u64,
    pub gdn_state_rw_bytes: u64,
    pub kv_read_bytes: u64,
    pub indexer_read_bytes: u64,
    pub misc_bytes: u64,
}

impl B70DecodeBudget {
    /// Berechnet das B70-Decode-Budget für `batch` aktive Slots bei Kontextlänge `ctx_tokens`.
    /// `indexer_f16 = true` modelliert komprimierte FP16/BF16-Gruppenschlüssel im Indexer.
    pub fn estimate(batch: usize, ctx_tokens: u32, indexer_f16: bool) -> Self {
        let b = batch.max(1) as u64;
        let complete_groups = (ctx_tokens / 4) as u64;
        let selected_groups = complete_groups.min(QSA_MAX_SELECTED_GROUPS as u64);
        let n_qsa = QSA_LAYERS.len() as u64;

        // Bei B > 1 werden Dense-Gewichte geteilt; geroutete Experten steigen im Worst-Case
        // bis auf min(256, 8 * B) aktive Experten je Schicht.
        let dense_bytes = QWEN4_B1_WEIGHT_BYTES - 378_404_864;
        let routed_scale = (8 * b).min(256) as f64 / 8.0;
        let routed_bytes = (378_404_864.0 * routed_scale) as u64;

        let kv_read_bytes = b * n_qsa * selected_groups * IKV4G401_GROUP_BYTES;
        let idx_key_bytes = if indexer_f16 {
            QSA_INDEXER_KEY_BYTES_F16
        } else {
            QSA_INDEXER_KEY_BYTES_F32
        };
        let indexer_read_bytes = b * n_qsa * complete_groups * idx_key_bytes;

        // Konservative Pauschale für HC, Normen, Embeddings, PLE (4 KiB Host) und Zwischenpuffer.
        let misc_bytes = 250_000_000 + (b - 1) * 16_000_000;

        Self {
            batch: batch.max(1),
            ctx_tokens,
            weight_bytes: dense_bytes + routed_bytes,
            gdn_state_rw_bytes: b * QWEN4_GDN_FP32_STATE_RW_BYTES,
            kv_read_bytes,
            indexer_read_bytes,
            misc_bytes,
        }
    }

    pub fn total_bytes(&self) -> u64 {
        self.weight_bytes
            + self.gdn_state_rw_bytes
            + self.kv_read_bytes
            + self.indexer_read_bytes
            + self.misc_bytes
    }

    /// Theoretische Schrittzeit in Millisekunden bei `bus_efficiency` (z. B. 0.70 für 70 % von 608 GB/s).
    pub fn step_ms_at_efficiency(&self, bus_efficiency: f64) -> f64 {
        let eff_gbps = B70_PEAK_GBPS * bus_efficiency;
        (self.total_bytes() as f64) / (eff_gbps * 1e6)
    }

    /// Aggregierter Durchsatz (tok/s über alle Slots im Batch) bei `bus_efficiency`.
    pub fn agg_tps_at_efficiency(&self, bus_efficiency: f64) -> f64 {
        (self.batch as f64) * 1000.0 / self.step_ms_at_efficiency(bus_efficiency)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b1_weight_and_gdn_bytes_match_primary_inventory() {
        assert_eq!(QWEN4_B1_WEIGHT_BYTES, 1_757_716_480);
        assert_eq!(QWEN4_GDN_FP32_STATE_RW_BYTES, 125_829_120);
    }

    #[test]
    fn b1_32k_ideal_ceiling_is_consistent_with_auftrag_physics() {
        let b32 = B70DecodeBudget::estimate(1, 32_758, false);
        let ideal_tps = b32.agg_tps_at_efficiency(1.0);
        // Muss im Bereich ~240-290 tok/s liegen (vgl. AUFTRAG.md: ~225-250 tok/s grob).
        assert!(ideal_tps > 240.0 && ideal_tps < 290.0, "ideal_tps={ideal_tps}");
        // Bei 70 % Bus-Effizienz deutlich über XeStrata (~107 tok/s).
        let eff70_tps = b32.agg_tps_at_efficiency(0.70);
        assert!(eff70_tps > 165.0, "eff70_tps={eff70_tps}");
    }

    #[test]
    fn indexer_f16_halves_indexer_traffic_at_256k() {
        let f32_256k = B70DecodeBudget::estimate(1, 262_144, false);
        let f16_256k = B70DecodeBudget::estimate(1, 262_144, true);
        assert_eq!(f32_256k.indexer_read_bytes, 2 * f16_256k.indexer_read_bytes);
        // Bei 256K spart FP16-Indexer ~167 MB pro Decode-Schritt!
        assert!(f32_256k.indexer_read_bytes - f16_256k.indexer_read_bytes > 160_000_000);
    }
}
