//! GGML-Tensortypen mit Blockgeometrie.
//!
//! Quelle der Blockgrößen: GGUF/ggml-Spezifikation (llama.cpp `ggml-common.h`).
//! Jede Zahl hier ist gegen die Bytegröße der echten Tensoren im Qwen4-Dateisatz
//! geprüft (siehe Test `real_dataset` und brain `fakt-2026-12-18-loader-inputs`).

/// Ein GGML-Datentyp, wie er im GGUF-Tensorkopf als `u32` steht.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GgmlType {
    F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,
    Q2K, Q3K, Q4K, Q5K, Q6K, Q8K,
    IQ2XXS, IQ2XS, IQ3XXS, IQ1S, IQ4NL, IQ3S, IQ2S, IQ4XS,
    I8, I16, I32, I64, F64, IQ1M, BF16, Q2_0, MXFP4,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        use GgmlType::*;
        Some(match v {
            0 => F32, 1 => F16, 2 => Q4_0, 3 => Q4_1, 6 => Q5_0, 7 => Q5_1, 8 => Q8_0, 9 => Q8_1,
            10 => Q2K, 11 => Q3K, 12 => Q4K, 13 => Q5K, 14 => Q6K, 15 => Q8K,
            16 => IQ2XXS, 17 => IQ2XS, 18 => IQ3XXS, 19 => IQ1S, 20 => IQ4NL, 21 => IQ3S,
            22 => IQ2S, 23 => IQ4XS, 24 => I8, 25 => I16, 26 => I32, 27 => I64, 28 => F64,
            29 => IQ1M, 30 => BF16, 39 => MXFP4, 42 => Q2_0,
            _ => return None,
        })
    }

    /// (Elemente je Block, Bytes je Block).
    pub const fn block(self) -> (u64, u64) {
        use GgmlType::*;
        match self {
            F32 => (1, 4), F16 => (1, 2), BF16 => (1, 2), F64 => (1, 8),
            I8 => (1, 1), I16 => (1, 2), I32 => (1, 4), I64 => (1, 8),
            Q4_0 => (32, 18), Q4_1 => (32, 20), Q5_0 => (32, 22), Q5_1 => (32, 24),
            Q8_0 => (32, 34), Q8_1 => (32, 36), IQ4NL => (32, 18),
            Q2K => (256, 84), Q3K => (256, 110), Q4K => (256, 144), Q5K => (256, 176),
            Q6K => (256, 210), Q8K => (256, 292),
            IQ2XXS => (256, 66), IQ2XS => (256, 74), IQ2S => (256, 82),
            IQ3XXS => (256, 98), IQ3S => (256, 110), IQ4XS => (256, 136),
            IQ1S => (256, 50), IQ1M => (256, 56),
            // f16 d + 64 × 2 Bit, Wert (q-1)·d; d darf negativ sein (Qwen3.8-Flash-Next, ffn_down).
            Q2_0 => (64, 18),
            // Exponent e + 32 × 4 Bit, Wert Tabelle[q]·2^(e-128); untere Nibbles sind Werte 0–15 (Mistral 5 Nano, Experten).
            MXFP4 => (32, 17),
        }
    }

    pub fn name(self) -> &'static str {
        use GgmlType::*;
        match self {
            F32 => "F32", F16 => "F16", BF16 => "BF16", F64 => "F64",
            I8 => "I8", I16 => "I16", I32 => "I32", I64 => "I64",
            Q4_0 => "Q4_0", Q4_1 => "Q4_1", Q5_0 => "Q5_0", Q5_1 => "Q5_1",
            Q8_0 => "Q8_0", Q8_1 => "Q8_1", IQ4NL => "IQ4_NL",
            Q2K => "Q2_K", Q3K => "Q3_K", Q4K => "Q4_K", Q5K => "Q5_K", Q6K => "Q6_K", Q8K => "Q8_K",
            IQ2XXS => "IQ2_XXS", IQ2XS => "IQ2_XS", IQ2S => "IQ2_S",
            IQ3XXS => "IQ3_XXS", IQ3S => "IQ3_S", IQ4XS => "IQ4_XS", IQ1S => "IQ1_S", IQ1M => "IQ1_M",
            Q2_0 => "Q2_0", MXFP4 => "MXFP4",
        }
    }
}

impl std::fmt::Display for GgmlType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.name()) }
}
