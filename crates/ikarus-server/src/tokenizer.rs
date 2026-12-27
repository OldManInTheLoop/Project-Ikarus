//! Qwen4 Byte-Level-BPE-Tokenizer (eigenständiger Neubau).
//!
//! Herkunft der Assets: Die Daten stammen aus dem Qwen4-GGUF bzw. dem daraus
//! extrahierten XeStrata-Tokenizer-Verzeichnis (`qwen4-gsq-iq3_xxs/tokenizer`:
//! `vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`). Die
//! Pre-Tokenizer-Regex ist die Qwen4-Konstante aus
//! `unsloth/Qwen4-35B-A3B-GGUF / llama.cpp 74e7f446`
//! (`LLAMA_VOCAB_PRE_TYPE_QWEN4`) und steht in `QWEN4_PRE_PATTERN`.
//!
//! Der Rust-Scanner bildet die Alternativen der Regex in ihrer Reihenfolge
//! nach (leftmost-first). Das ist wichtig, weil sich die Zweige überlappen:
//! Kontraktionen (`'s`, `'re`, ...) müssen vor der Satzzeichen-Gruppe greifen,
//! Buchstaben inklusive `\p{M}` vor der Satzzeichen-Gruppe, und die
//! Newline-Whitespace-Gruppe vor der abschließenden Whitespace-Gruppe. Die
//! Regex-Lookahead `\s+(?!\S)` aus dem letzten Zweig wird über die
//! Backtracking-Semantik der Regex nachgebildet: Ein Whitespace-Lauf am
//! Textende wird ganz genommen, ein Lauf mit mindestens zwei Zeichen vor
//! Nicht-Whitespace lässt das letzte Zeichen für den nächsten Treffer übrig,
//! und ein einzelnes Whitespace-Zeichen vor Nicht-Whitespace fällt an `\s+`.
//! Die Unicode-Klassen werden über die Unicode-Tabellen der `regex`-Crate
//! geprüft; `char::is_alphabetic` wäre hier nicht äquivalent, weil es
//! Markierungszeichen (z.B. U+0345) mitzählt.

use ikarus_loader::Value as GgufValue;
use regex::Regex;
use serde_json::Value as JsonValue;
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

/// Qwen4-Pre-Tokenizer, wie in `tokenizer.json` (`pre_pattern`) und in
/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN4` hinterlegt.
pub const QWEN4_PRE_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const IM_START_TOKEN: &str = "<|im_start|>";
const IM_END_TOKEN: &str = "<|im_end|>";
const DEFAULT_IM_START_ID: u32 = 248045;
const DEFAULT_IM_END_ID: u32 = 248046;

/// GGUF-Token-Typ CONTROL: Spezialtoken, nur mit `allow_special=true` als
/// eigenständige ID emittiert.
const TYPE_CONTROL: u8 = 3;

/// USER_DEFINED: So führt Flash-Next `<think>`, `<tool_call>` und `<tool_response>`. Sie gelten wie bei Qwen4 als CONTROL.
const TYPE_USER_DEFINED: u8 = 4;
/// `tokenizer.ggml.pre` von Qwen3.8-Flash-Next. Die Regex ist in llama.cpp zeichengleich mit `QWEN4_PRE_PATTERN`.
const PRE_FLASH_NEXT: &str = "qwen35";
/// `tokenizer.ggml.pre` von Mistral 5 Nano.
const PRE_NANO: &str = "tekken-num3";
/// `config.pattern` aus Mistrals eigener `tekken.json` (v15, SHA-256 27aeaa4a…1bb70c). `nano_pre_token_end` bildet sie nach.
pub const TEKKEN_V15_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Modellfamilie: bestimmt Vorzerlegung, Chat-Vorlage und Antwortformat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family { Qwen4, FlashNext, Nano }

const FLAG_L: u8 = 1;
const FLAG_M: u8 = 2;
const FLAG_N: u8 = 4;
const FLAG_S: u8 = 8;
const FLAG_CRLF: u8 = 16;
/// Lu oder Lt.
const FLAG_UP: u8 = 32;
/// Ll. Buchstaben ohne `UP` und `LOW` (Lm, Lo) und Marken gelten in der Tekken-Regel als beides.
const FLAG_LOW: u8 = 64;

const BPE_HEAP_MIN: usize = 64;
const NO_INDEX: usize = usize::MAX;

/// `(Rang, Position, Ergebnis-ID, linkes Symbol, rechtes Symbol)`.
type HeapEntry = (u32, usize, u32, u32, u32);

#[derive(Clone, Copy, Debug)]
struct MergeRule {
    rank: u32,
    result: u32,
}

/// Ein geladener Qwen4-Tokenizer.
///
/// Alle Methoden sind frei von Panics bei ungültigen Token-IDs: unbekannte IDs
/// liefern in [`decode_token_bytes`](Self::decode_token_bytes) ein leeres
/// `Vec` und werden in [`decode`](Self::decode) übersprungen.
pub struct QwenTokenizer {
    /// Token-String -> ID (enthält auch Spezialtoken-Strings).
    vocab: HashMap<String, u32>,
    /// `(links << 32) | rechts` -> Rang und Ergebnis-ID der Merge-Regel.
    merges: HashMap<u64, MergeRule>,
    /// Rohbytes je Token-ID; der Speicher ist für Streaming-Dekodierung bereit.
    token_bytes: Vec<Vec<u8>>,
    /// GGUF-Token-Typ je ID (1 = normal, 3 = CONTROL, 5 = UNUSED/PAD).
    token_types: Vec<u8>,
    /// Für alle 256 Bytes: die Token-ID des byte-gemappten Einzelzeichens.
    byte_char_ids: [u32; 256],
    /// Spezialtoken-Strings nach Anfangszeichen, längster String zuerst.
    specials_by_first: HashMap<char, Vec<(String, u32)>>,
    ignore_merges: bool,
    eos_id: u32,
    im_start_id: u32,
    im_end_id: u32,
    family: Family,
}

impl QwenTokenizer {
    /// Qwen3.8-Flash-Next: eigene Chat-Vorlage.
    pub fn flash_next(&self) -> bool { self.family == Family::FlashNext }

    /// Mistral 5 Nano: Tekken-Vorzerlegung, eigene Chat-Vorlage und eigenes Antwortformat.
    pub fn nano(&self) -> bool { self.family == Family::Nano }


    /// Lädt `vocab.json`, `merges.txt`, `token_type.json` und `tokenizer.json`
    /// aus einem Tokenizer-Verzeichnis.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let vocab_path = dir.join("vocab.json");
        let merges_path = dir.join("merges.txt");
        let types_path = dir.join("token_type.json");
        let cfg_path = dir.join("tokenizer.json");

        let vocab_text = read_text(&vocab_path)?;
        let vocab: HashMap<String, u32> = serde_json::from_str(&vocab_text)
            .map_err(|e| format!("{}: ungültiges JSON: {e}", vocab_path.display()))?;
        if vocab.is_empty() {
            return Err(format!("{}: Vokabular ist leer", vocab_path.display()));
        }

        let merges_text = read_text(&merges_path)?;
        let merges: Vec<String> = merges_text.lines().map(str::to_owned).collect();

        let types_text = read_text(&types_path)?;
        let token_types: Vec<u8> = serde_json::from_str(&types_text)
            .map_err(|e| format!("{}: ungültige Token-Typen: {e}", types_path.display()))?;

        let cfg_text = read_text(&cfg_path)?;
        let cfg: JsonValue = serde_json::from_str(&cfg_text)
            .map_err(|e| format!("{}: ungültiges JSON: {e}", cfg_path.display()))?;
        let obj = cfg
            .as_object()
            .ok_or_else(|| format!("{}: JSON-Objekt erwartet", cfg_path.display()))?;

        if let Some(model) = obj.get("model") {
            let model = model
                .as_str()
                .ok_or_else(|| format!("{}: \"model\" muss ein String sein", cfg_path.display()))?;
            if model != "gpt2" {
                return Err(format!(
                    "{}: Tokenizer-Modell {model:?}, erwartet \"gpt2\" (Byte-Level-BPE)",
                    cfg_path.display()
                ));
            }
        }
        let flash_next = obj.get("pre").and_then(JsonValue::as_str) == Some(PRE_FLASH_NEXT);
        if let Some(pre) = obj.get("pre") {
            let pre = pre
                .as_str()
                .ok_or_else(|| format!("{}: \"pre\" muss ein String sein", cfg_path.display()))?;
            if pre != "qwen4" && pre != PRE_FLASH_NEXT {
                return Err(format!(
                    "{}: Pre-Tokenizer {pre:?} wird nicht unterstützt (erwartet \"qwen4\" oder \"qwen35\")",
                    cfg_path.display()
                ));
            }
        }
        if let Some(pattern) = obj.get("pre_pattern") {
            let pattern = pattern.as_str().ok_or_else(|| {
                format!(
                    "{}: \"pre_pattern\" muss ein String sein",
                    cfg_path.display()
                )
            })?;
            if pattern != QWEN4_PRE_PATTERN {
                return Err(format!(
                    "{}: pre_pattern weicht von der Qwen4-Konstante ab",
                    cfg_path.display()
                ));
            }
        }
        let ignore_merges = match obj.get("ignore_merges") {
            Some(v) => v.as_bool().ok_or_else(|| {
                format!("{}: \"ignore_merges\" muss bool sein", cfg_path.display())
            })?,
            None => true,
        };
        let eos_hint = obj
            .get("special_ids")
            .and_then(|v| v.get("tokenizer.ggml.eos_token_id"))
            .and_then(|v| v.as_u64())
            .map(|v| {
                u32::try_from(v).map_err(|_| {
                    format!(
                        "{}: eos_token_id {v} passt nicht in u32",
                        cfg_path.display()
                    )
                })
            })
            .transpose()?;

        let n = vocab.len();
        let mut tokens = vec![String::new(); n];
        let mut seen = vec![false; n];
        for (tok, id) in vocab {
            let idx = id as usize;
            if idx >= n {
                return Err(format!(
                    "{}: Token-ID {id} liegt außerhalb von 0..{n}",
                    vocab_path.display()
                ));
            }
            if seen[idx] {
                return Err(format!(
                    "{}: Token-ID {id} ist mehrfach vergeben",
                    vocab_path.display()
                ));
            }
            seen[idx] = true;
            tokens[idx] = tok;
        }
        if let Some(missing) = seen.iter().position(|&s| !s) {
            return Err(format!(
                "{}: Token-IDs sind nicht lückenlos (erste fehlende ID {missing})",
                vocab_path.display()
            ));
        }

        Self::build(tokens, merges, token_types, ignore_merges, eos_hint, if flash_next { Family::FlashNext } else { Family::Qwen4 })
    }

    /// Lädt den Tokenizer aus den `tokenizer.ggml.*`-Metadaten eines GGUF.
    ///
    /// Die Pre-Tokenizer-Regex ist die Qwen4-Konstante. Ein abweichendes
    /// `tokenizer.ggml.pre` wird abgelehnt, damit ein GGUF mit anderer
    /// Vorzerlegung nicht stillschweigend falsche IDs ergibt.
    pub fn from_gguf(gguf: &Path) -> Result<Self, String> {
        let file = ikarus_loader::GgufFile::open(gguf)
            .map_err(|e| format!("GGUF {}: {e}", gguf.display()))?;

        match file.get("tokenizer.ggml.model").and_then(GgufValue::as_str) {
            Some("gpt2") => {}
            Some(other) => {
                return Err(format!(
                    "GGUF {}: tokenizer.ggml.model = {other:?}, erwartet \"gpt2\"",
                    gguf.display()
                ));
            }
            None => {
                return Err(format!(
                    "GGUF {}: tokenizer.ggml.model fehlt oder ist kein String",
                    gguf.display()
                ));
            }
        }
        let family = match file.get("tokenizer.ggml.pre").and_then(|v| v.as_str()) {
            Some(PRE_FLASH_NEXT) => Family::FlashNext,
            Some(PRE_NANO) => Family::Nano,
            _ => Family::Qwen4,
        };
        if let Some(pre) = file.get("tokenizer.ggml.pre") {
            let pre = pre.as_str().ok_or_else(|| {
                format!(
                    "GGUF {}: tokenizer.ggml.pre ist kein String",
                    gguf.display()
                )
            })?;
            if pre != "qwen4" && pre != PRE_FLASH_NEXT && pre != PRE_NANO {
                return Err(format!(
                    "GGUF {}: tokenizer.ggml.pre = {pre:?} wird nicht unterstützt (erwartet \"qwen4\", \"qwen35\" oder \"tekken-num3\")",
                    gguf.display()
                ));
            }
        }

        let tokens = string_array(&file, "tokenizer.ggml.tokens", gguf)?;
        let merges = string_array(&file, "tokenizer.ggml.merges", gguf)?;
        let token_types = match file.get("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(values)) => {
                let mut types = Vec::with_capacity(values.len());
                for (i, v) in values.iter().enumerate() {
                    let n = v.as_u64().ok_or_else(|| {
                        format!(
                            "GGUF {}: tokenizer.ggml.token_type[{i}] ist keine nichtnegative Ganzzahl",
                            gguf.display()
                        )
                    })?;
                    let ty = u8::try_from(n).map_err(|_| {
                        format!(
                            "GGUF {}: tokenizer.ggml.token_type[{i}] = {n} passt nicht in u8",
                            gguf.display()
                        )
                    })?;
                    types.push(ty);
                }
                types
            }
            Some(_) => {
                return Err(format!(
                    "GGUF {}: tokenizer.ggml.token_type ist kein Array",
                    gguf.display()
                ));
            }
            None => vec![1u8; tokens.len()],
        };
        let eos_hint = match file.get("tokenizer.ggml.eos_token_id") {
            Some(v) => {
                let n = v.as_u64().ok_or_else(|| {
                    format!(
                        "GGUF {}: tokenizer.ggml.eos_token_id ist keine nichtnegative Ganzzahl",
                        gguf.display()
                    )
                })?;
                Some(u32::try_from(n).map_err(|_| {
                    format!(
                        "GGUF {}: tokenizer.ggml.eos_token_id = {n} passt nicht in u32",
                        gguf.display()
                    )
                })?)
            }
            None => None,
        };

        Self::build(tokens, merges, token_types, true, eos_hint, family)
    }

    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }

    /// EOS-ID aus `tokenizer.ggml.eos_token_id` bzw. `<|im_end|>`.
    pub fn eos_token_id(&self) -> u32 {
        self.eos_id
    }

    pub fn im_start_id(&self) -> u32 {
        self.im_start_id
    }

    pub fn im_end_id(&self) -> u32 {
        self.im_end_id
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Text -> IDs.
    ///
    /// `allow_special=false`: reine Byte-Level-BPE; auch Spezialmarker werden
    /// als gewöhnlicher Text zerlegt. `allow_special=true`: vollständige
    /// CONTROL-Spezialtoken-Strings (`token_type==3`, z.B. `<|im_start|>`,
    /// `<|im_end|>`, `<tool_call>`, `<think>`) werden an jeder Position als
    /// längster passender String als eigene ID emittiert.
    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !allow_special || self.specials_by_first.is_empty() {
            self.encode_plain_into(text, &mut out);
            return out;
        }

        let mut plain_start = 0usize;
        let mut pos = 0usize;
        while pos < text.len() {
            let c = match char_at(text, pos) {
                Some(c) => c,
                None => break,
            };
            let mut matched: Option<(usize, u32)> = None;
            if let Some(candidates) = self.specials_by_first.get(&c) {
                for (tok, id) in candidates {
                    if text[pos..].starts_with(tok.as_str()) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if plain_start < pos {
                    self.encode_plain_into(&text[plain_start..pos], &mut out);
                }
                out.push(id);
                pos += len;
                plain_start = pos;
            } else {
                pos += c.len_utf8();
            }
        }
        if plain_start < text.len() {
            self.encode_plain_into(&text[plain_start..], &mut out);
        }
        out
    }

    /// IDs -> Rohbytes je Token (für inkrementelles Streaming).
    ///
    /// Ungültige IDs (außerhalb des Vokabulars) liefern ein leeres `Vec`.
    /// Das ist absichtlich fehlerfrei statt panisch; gültige Qwen4-Tokens
    /// ergeben ihre exakten Byte-Level-BPE-Rohbytes.
    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        self.token_bytes_for(id).to_vec()
    }

    /// IDs -> verlustfreier UTF-8-String (`String::from_utf8_lossy`).
    /// Ungültige IDs werden übersprungen.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            raw.extend_from_slice(self.token_bytes_for(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    fn token_bytes_for(&self, id: u32) -> &[u8] {
        self.token_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn build(
        tokens: Vec<String>,
        merge_lines: Vec<String>,
        mut token_types: Vec<u8>,
        ignore_merges: bool,
        eos_hint: Option<u32>,
        family: Family,
    ) -> Result<Self, String> {
        if family == Family::FlashNext {
            for t in &mut token_types { if *t == TYPE_USER_DEFINED { *t = TYPE_CONTROL; } }
        }
        let n = tokens.len();
        if n == 0 {
            return Err("Vokabular ist leer".to_string());
        }
        if n > u32::MAX as usize {
            return Err(format!("Vokabular mit {n} Einträgen überschreitet u32-IDs"));
        }
        if token_types.len() != n {
            return Err(format!(
                "token_type hat {} Einträge, Vokabular hat {n}",
                token_types.len()
            ));
        }
        if let Some(id) = eos_hint
            && id as usize >= n
        {
            return Err(format!("eos_token_id {id} liegt außerhalb von 0..{n}"));
        }

        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(n);
        let mut token_bytes: Vec<Vec<u8>> = Vec::with_capacity(n);
        let mut specials_raw: Vec<(String, u32)> = Vec::new();
        for (idx, tok) in tokens.into_iter().enumerate() {
            let id = idx as u32;
            if vocab.contains_key(&tok) {
                return Err(format!("Vokabular enthält Token {tok:?} mehrfach"));
            }
            let bytes = token_str_to_bytes(&tok);
            if token_types[idx] == TYPE_CONTROL {
                specials_raw.push((tok.clone(), id));
            }
            vocab.insert(tok, id);
            token_bytes.push(bytes);
        }

        let mut byte_char_ids = [0u32; 256];
        for (b, slot) in byte_char_ids.iter_mut().enumerate() {
            let ch = byte_to_unicode(b as u8);
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let id = *vocab.get(s).ok_or_else(|| {
                format!(
                    "Vokabular enthält das Byte-Token für Byte 0x{b:02x} (U+{:04X}) nicht",
                    ch as u32
                )
            })?;
            if token_types[id as usize] == TYPE_CONTROL {
                return Err(format!(
                    "Byte-Token für Byte 0x{b:02x} ist als CONTROL-Spezialtoken markiert"
                ));
            }
            *slot = id;
        }

        let mut merges: HashMap<u64, MergeRule> = HashMap::with_capacity(merge_lines.len());
        for (rank, line) in merge_lines.iter().enumerate() {
            let (left, right) = line
                .split_once(' ')
                .ok_or_else(|| format!("merges.txt Zeile {}: kein Paar: {line:?}", rank + 1))?;
            if left.is_empty() || right.is_empty() || right.contains(' ') {
                return Err(format!(
                    "merges.txt Zeile {}: kein Paar aus zwei Token: {line:?}",
                    rank + 1
                ));
            }
            let left_id = *vocab.get(left).ok_or_else(|| {
                format!(
                    "merges.txt Zeile {}: linkes Token {left:?} nicht im Vokabular",
                    rank + 1
                )
            })?;
            let right_id = *vocab.get(right).ok_or_else(|| {
                format!(
                    "merges.txt Zeile {}: rechtes Token {right:?} nicht im Vokabular",
                    rank + 1
                )
            })?;
            let merged = format!("{left}{right}");
            let result = *vocab.get(merged.as_str()).ok_or_else(|| {
                format!(
                    "merges.txt Zeile {}: Ergebnis {merged:?} nicht im Vokabular",
                    rank + 1
                )
            })?;
            if token_types[left_id as usize] == TYPE_CONTROL
                || token_types[right_id as usize] == TYPE_CONTROL
                || token_types[result as usize] == TYPE_CONTROL
            {
                return Err(format!(
                    "merges.txt Zeile {}: Merge verwendet ein CONTROL-Spezialtoken",
                    rank + 1
                ));
            }
            let rank = u32::try_from(rank)
                .map_err(|_| format!("merges.txt: Rang {rank} passt nicht in u32"))?;
            // Tekken verschmilzt nach dem Rang des Ergebnisses (= ID-Reihenfolge), bei Gleichstand links zuerst.
            let rank = if family == Family::Nano { result } else { rank };
            merges.insert(pair_key(left_id, right_id), MergeRule { rank, result });
        }

        let mut specials_by_first: HashMap<char, Vec<(String, u32)>> = HashMap::new();
        for (tok, id) in specials_raw {
            if let Some(c) = tok.chars().next() {
                specials_by_first.entry(c).or_default().push((tok, id));
            }
        }
        for candidates in specials_by_first.values_mut() {
            candidates.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        }

        // Nano hat keine ChatML-Marker. Die Qwen-Vorgaben wären dort gewöhnliche Wörter und stoppten mitten im Text.
        let (no_start, no_end) = if family == Family::Nano { (u32::MAX, u32::MAX) } else { (DEFAULT_IM_START_ID, DEFAULT_IM_END_ID) };
        if family == Family::Nano && eos_hint.is_none() { return Err("tokenizer.ggml.eos_token_id fehlt".into()); }
        let eos_id = match eos_hint {
            Some(id) => id,
            None => vocab
                .get(IM_END_TOKEN)
                .copied()
                .unwrap_or(DEFAULT_IM_END_ID),
        };
        let im_start_id = vocab
            .get(IM_START_TOKEN)
            .copied()
            .unwrap_or(no_start);
        let im_end_id = vocab
            .get(IM_END_TOKEN)
            .copied()
            .unwrap_or(no_end);

        Ok(Self {
            vocab,
            merges,
            token_bytes,
            token_types,
            byte_char_ids,
            specials_by_first,
            ignore_merges,
            eos_id,
            im_start_id,
            im_end_id,
            family,
        })
    }

    fn encode_plain_into(&self, text: &str, out: &mut Vec<u32>) {
        let mut pos = 0usize;
        if self.nano() {
            let mut digits_end = 0;
            while pos < text.len() {
                let end = nano_pre_token_end(text, pos, &mut digits_end);
                self.encode_piece(&text[pos..end], out);
                pos = end;
            }
            return;
        }
        while pos < text.len() {
            let end = pre_token_end(text, pos);
            debug_assert!(end > pos && end <= text.len());
            self.encode_piece(&text[pos..end], out);
            pos = end;
        }
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let bytes = piece.as_bytes();
        if self.ignore_merges {
            let mut mapped = String::with_capacity(bytes.len());
            for &b in bytes {
                mapped.push(byte_to_unicode(b));
            }
            if let Some(&id) = self.vocab.get(mapped.as_str())
                && self.token_types[id as usize] != TYPE_CONTROL
            {
                out.push(id);
                return;
            }
        }

        let mut ids: Vec<u32> = Vec::with_capacity(bytes.len());
        for &b in bytes {
            ids.push(self.byte_char_ids[b as usize]);
        }
        if ids.len() == 1 {
            out.push(ids[0]);
        } else {
            self.bpe_into(&ids, out);
        }
    }

    fn bpe_into(&self, initial: &[u32], out: &mut Vec<u32>) {
        if initial.len() <= BPE_HEAP_MIN {
            self.bpe_small(initial, out);
        } else {
            self.bpe_heap(initial, out);
        }
    }

    fn bpe_small(&self, initial: &[u32], out: &mut Vec<u32>) {
        let mut parts: Vec<u32> = initial.to_vec();
        while parts.len() > 1 {
            let mut best_idx = usize::MAX;
            let mut best_rank = u32::MAX;
            let mut best_result = 0u32;
            for i in 0..parts.len() - 1 {
                if let Some(rule) = self.merges.get(&pair_key(parts[i], parts[i + 1]))
                    && rule.rank < best_rank
                {
                    best_rank = rule.rank;
                    best_idx = i;
                    best_result = rule.result;
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            parts[best_idx] = best_result;
            parts.remove(best_idx + 1);
        }
        out.extend_from_slice(&parts);
    }

    fn bpe_heap(&self, initial: &[u32], out: &mut Vec<u32>) {
        let n = initial.len();
        let mut parts: Vec<u32> = initial.to_vec();
        let mut gone = vec![false; n];
        let mut nxt: Vec<usize> = (0..n)
            .map(|i| if i + 1 < n { i + 1 } else { NO_INDEX })
            .collect();
        let mut prv: Vec<usize> = (0..n)
            .map(|i| if i == 0 { NO_INDEX } else { i - 1 })
            .collect();
        let mut heap: BinaryHeap<Reverse<HeapEntry>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some(rule) = self.merges.get(&pair_key(parts[i], parts[i + 1])) {
                heap.push(Reverse((rule.rank, i, rule.result, parts[i], parts[i + 1])));
            }
        }
        while let Some(Reverse((_rank, i, result, left, right))) = heap.pop() {
            if gone[i] || parts[i] != left {
                continue;
            }
            let j = nxt[i];
            if j == NO_INDEX || gone[j] || parts[j] != right {
                continue;
            }
            parts[i] = result;
            gone[j] = true;
            let k = nxt[j];
            nxt[i] = k;
            if k != NO_INDEX {
                prv[k] = i;
                if let Some(rule) = self.merges.get(&pair_key(parts[i], parts[k])) {
                    heap.push(Reverse((rule.rank, i, rule.result, parts[i], parts[k])));
                }
            }
            let p = prv[i];
            if p != NO_INDEX
                && let Some(rule) = self.merges.get(&pair_key(parts[p], parts[i]))
            {
                heap.push(Reverse((rule.rank, p, rule.result, parts[p], parts[i])));
            }
        }
        for (i, &tok) in parts.iter().enumerate() {
            if !gone[i] {
                out.push(tok);
            }
        }
    }
}

fn read_text(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn string_array(
    file: &ikarus_loader::GgufFile,
    key: &str,
    gguf: &Path,
) -> Result<Vec<String>, String> {
    let values = match file.get(key) {
        Some(GgufValue::Array(values)) => values,
        Some(_) => {
            return Err(format!(
                "GGUF {}: {key} ist kein Array von Strings",
                gguf.display()
            ));
        }
        None => {
            return Err(format!("GGUF {}: {key} fehlt", gguf.display()));
        }
    };
    let mut out = Vec::with_capacity(values.len());
    for (i, v) in values.iter().enumerate() {
        let s = v
            .as_str()
            .ok_or_else(|| format!("GGUF {}: {key}[{i}] ist kein String", gguf.display()))?;
        out.push(s.to_owned());
    }
    Ok(out)
}

#[inline]
fn pair_key(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | right as u64
}

/// GPT-2-Byte->Unicode-Tabelle (Bytes 33..=126, 161..=172, 174..=255 bleiben,
/// die übrigen 68 Bytes werden auf U+0100..=U+0143 abgebildet).
fn byte_to_unicode(b: u8) -> char {
    match b {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => char::from(b),
        _ => {
            let n = if b <= 0x20 {
                b as u32
            } else if b <= 0xa0 {
                33 + (b as u32 - 0x7f)
            } else {
                // 0xad
                67
            };
            char::from_u32(0x100 + n).expect("Byte-Level-Unicode ist gültiges Unicode")
        }
    }
}

fn unicode_to_byte(c: char) -> Option<u8> {
    let u = c as u32;
    match u {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => Some(u as u8),
        0x100..=0x120 => Some((u - 0x100) as u8),
        0x121..=0x142 => Some((0x7f + (u - 0x121)) as u8),
        0x143 => Some(0xad),
        _ => None,
    }
}

fn token_str_to_bytes(token: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(token.len());
    for ch in token.chars() {
        if let Some(b) = unicode_to_byte(ch) {
            out.push(b);
        } else {
            // Fehlerfrei für ungewöhnliche Vokabulare; Qwen4 enthält nur
            // Zeichen des GPT-2-Byte-Alphabets, Spezialtoken sind druckbares ASCII.
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

fn regex_letter() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A\p{L}\z").expect("Unicode-Buchstabenklasse"))
}

fn regex_upper() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A[\p{Lu}\p{Lt}]\z").expect("Unicode-Großbuchstaben"))
}

fn regex_lower() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A\p{Ll}\z").expect("Unicode-Kleinbuchstaben"))
}

fn regex_mark() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A\p{M}\z").expect("Unicode-Markierungsklasse"))
}

fn regex_number() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A\p{N}\z").expect("Unicode-Zahlenklasse"))
}

fn regex_space() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A\s\z").expect("Unicode-Whitespaceklasse"))
}

thread_local! {
    static CHAR_CLASS_CACHE: RefCell<HashMap<char, u8>> = RefCell::new(HashMap::new());
}

#[inline]
fn char_flags(c: char) -> u8 {
    if c.is_ascii() {
        let mut f = 0u8;
        if c.is_ascii_alphabetic() {
            f |= FLAG_L | if c.is_ascii_uppercase() { FLAG_UP } else { FLAG_LOW };
        }
        if c.is_ascii_digit() {
            f |= FLAG_N;
        }
        if matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r') {
            f |= FLAG_S;
        }
        if matches!(c, '\r' | '\n') {
            f |= FLAG_CRLF;
        }
        return f;
    }

    CHAR_CLASS_CACHE.with(|cache| {
        let cached = cache.borrow().get(&c).copied();
        if let Some(f) = cached {
            return f;
        }
        let mut buf = [0u8; 4];
        let s = c.encode_utf8(&mut buf);
        let mut f = 0u8;
        if regex_letter().is_match(s) {
            f |= FLAG_L;
            if regex_upper().is_match(s) {
                f |= FLAG_UP;
            } else if regex_lower().is_match(s) {
                f |= FLAG_LOW;
            }
        }
        if regex_mark().is_match(s) {
            f |= FLAG_M;
        }
        if regex_number().is_match(s) {
            f |= FLAG_N;
        }
        if regex_space().is_match(s) {
            f |= FLAG_S;
        }
        cache.borrow_mut().insert(c, f);
        f
    })
}

#[inline]
fn char_at(text: &str, pos: usize) -> Option<char> {
    if pos >= text.len() {
        return None;
    }
    text[pos..].chars().next()
}

#[inline]
fn is_other(flags: u8) -> bool {
    flags & (FLAG_S | FLAG_L | FLAG_M | FLAG_N) == 0
}

fn contraction_len(text: &str, pos: usize) -> usize {
    let bytes = text.as_bytes();
    if pos + 1 >= bytes.len() {
        return 0;
    }
    let b1 = bytes[pos + 1];
    if matches!(b1, b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D') {
        return 2;
    }
    if pos + 2 >= bytes.len() {
        return 0;
    }
    let c1 = b1.to_ascii_lowercase();
    let c2 = bytes[pos + 2].to_ascii_lowercase();
    if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
        3
    } else {
        0
    }
}

fn consume_lm(text: &str, mut p: usize) -> usize {
    while let Some(c) = char_at(text, p) {
        if char_flags(c) & (FLAG_L | FLAG_M) == 0 {
            break;
        }
        p += c.len_utf8();
    }
    p
}

fn consume_other(text: &str, mut p: usize) -> usize {
    while let Some(c) = char_at(text, p) {
        if !is_other(char_flags(c)) {
            break;
        }
        p += c.len_utf8();
    }
    p
}

fn consume_crlf(text: &str, mut p: usize) -> usize {
    let bytes = text.as_bytes();
    while p < bytes.len() && matches!(bytes[p], b'\r' | b'\n') {
        p += 1;
    }
    p
}

/// Gibt das Ende des nächsten Pre-Tokenizer-Stücks ab Byte-Offset `pos` zurück.
///
/// Die Zweige entsprechen exakt der Reihenfolge in [`QWEN4_PRE_PATTERN`]:
/// 1. Kontraktion (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`, case-insens.)
/// 2. `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`
/// 3. `\p{N}` (einzelne Ziffer)
/// 4. ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
/// 5. `\s*[\r\n]+`
/// 6. `\s+(?!\S)`
/// 7. `\s+`
fn pre_token_end(text: &str, pos: usize) -> usize {
    let c = match char_at(text, pos) {
        Some(c) => c,
        None => return pos,
    };

    // 1. Kontraktionen zuerst, damit "'s" nicht als "'" + "s" zerfällt.
    if c == '\'' {
        let len = contraction_len(text, pos);
        if len != 0 {
            return pos + len;
        }
    }

    let flags = char_flags(c);

    // 2. Optionales Nicht-CRLF/Buchstabe/Ziffer-Zeichen, dann L/M-Lauf.
    // Ein führendes M ist selbst Teil des L/M-Laufs; die beiden Fälle
    // liefern damit dieselbe Spanne.
    if flags & (FLAG_L | FLAG_M) != 0 {
        return consume_lm(text, pos);
    }
    if flags & (FLAG_CRLF | FLAG_L | FLAG_N) == 0 {
        let next = pos + c.len_utf8();
        if let Some(c2) = char_at(text, next)
            && char_flags(c2) & (FLAG_L | FLAG_M) != 0
        {
            return consume_lm(text, next);
        }
    }

    // 3. Einzelne Zahl (\p{N}), keine Zifferngruppen.
    if flags & FLAG_N != 0 {
        return pos + c.len_utf8();
    }

    // 4. Satzzeichen/Symbol-Lauf mit optionalem führendem Leerzeichen und
    // nachfolgenden CR/LF-Zeichen.
    if c == ' ' {
        let next = pos + 1;
        if let Some(c2) = char_at(text, next)
            && is_other(char_flags(c2))
        {
            let end = consume_other(text, next);
            return consume_crlf(text, end);
        }
    } else if is_other(flags) {
        let end = consume_other(text, pos);
        return consume_crlf(text, end);
    }

    if flags & FLAG_S != 0 {
        return space_end(text, pos);
    }

    // Jedes Unicode-Zeichen fällt in mindestens eine der Klassen oben; falls
    // doch nicht, ist ein einzelnes Zeichen ein sicherer Fortschritt.
    pos + c.len_utf8()
}

/// Whitespace-Gruppen am Ende beider Regeln: `\s*[\r\n]+|\s+(?!\S)|\s+`. Die erste gewinnt bei jedem Lauf
/// mit Newline und endet hinter dem letzten CR/LF darin (der Rest bleibt für die anderen).
fn space_end(text: &str, pos: usize) -> usize {
    let mut p = pos;
    let mut last_char_start = pos;
    let mut last_newline_end = None;
    while let Some(cc) = char_at(text, p) {
        if char_flags(cc) & FLAG_S == 0 {
            break;
        }
        last_char_start = p;
        let next = p + cc.len_utf8();
        if matches!(cc, '\r' | '\n') {
            last_newline_end = Some(next);
        }
        p = next;
    }
    let run_end = p;
    if let Some(end) = last_newline_end {
        return end;
    }
    // Alt 6: \s+(?!\S). Am Textende den ganzen Lauf nehmen; sonst
    // backtrackt \s+ um ein Zeichen, sofern mindestens zwei vorhanden
    // sind (das letzte Zeichen wird dann nicht-\S und erfüllt den Lookahead).
    if run_end == text.len() {
        return run_end;
    }
    if last_char_start > pos {
        return last_char_start;
    }
    run_end
}

/// Die beiden Buchstabenzweige von [`TEKKEN_V15_PATTERN`] ab `at`, ohne das optionale Vorzeichen.
/// `lower`: `[Lu Lt Lm Lo M]*[Ll Lm Lo M]+`, sonst `[Lu Lt Lm Lo M]+[Ll Lm Lo M]*`.
fn nano_letters(text: &str, at: usize, lower: bool) -> Option<usize> {
    let word = |c: char| char_flags(c) & (FLAG_L | FLAG_M) != 0;
    let (mut p, mut both) = (at, None);
    while let Some(c) = char_at(text, p).filter(|&c| word(c) && char_flags(c) & FLAG_LOW == 0) {
        p += c.len_utf8();
        if char_flags(c) & FLAG_UP == 0 { both = Some(p); }
    }
    if !lower { return (p > at).then_some(p); }
    if !char_at(text, p).is_some_and(|c| char_flags(c) & FLAG_LOW != 0) {
        // Kein Kleinbuchstabe dahinter: Der Lauf gibt bis zum letzten Zeichen nach, das beides ist.
        return both;
    }
    while let Some(c) = char_at(text, p).filter(|&c| word(c) && char_flags(c) & FLAG_UP == 0) { p += c.len_utf8(); }
    Some(p)
}

/// Ende des nächsten Stücks nach [`TEKKEN_V15_PATTERN`]. `digits_end` merkt sich das Ende eines
/// Ziffernlaufs: Nach dem ersten Stück ist der Rest durch drei teilbar, ein langer Lauf wird so nur einmal gezählt.
fn nano_pre_token_end(text: &str, pos: usize, digits_end: &mut usize) -> usize {
    let Some(c) = char_at(text, pos) else { return pos };
    let (flags, next) = (char_flags(c), pos + c.len_utf8());
    let prefix = flags & (FLAG_CRLF | FLAG_L | FLAG_N) == 0;
    for lower in [true, false] {
        let hit = if prefix { nano_letters(text, next, lower) } else { None };
        if let Some(end) = hit.or_else(|| nano_letters(text, pos, lower)) { return end; }
    }
    if flags & FLAG_N != 0 {
        let digits = || text[pos..].char_indices().take_while(|&(_, c)| char_flags(c) & FLAG_N != 0);
        let take = if pos < *digits_end { 3 } else {
            let n = digits().map(|(i, c)| *digits_end = pos + i + c.len_utf8()).count();
            (n - 1) % 3 + 1
        };
        return digits().nth(take - 1).map_or(next, |(i, c)| pos + i + c.len_utf8());
    }
    // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`; anders als bei Qwen gehören Marken dazu.
    let other = |c: char| char_flags(c) & (FLAG_S | FLAG_L | FLAG_N) == 0;
    let mut p = if c == ' ' { next } else { pos };
    let start = p;
    while let Some(c) = char_at(text, p).filter(|&c| other(c)) { p += c.len_utf8(); }
    if p > start {
        while matches!(text.as_bytes().get(p), Some(b'\r' | b'\n' | b'/')) { p += 1; }
        return p;
    }
    space_end(text, pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_unicode_roundtrip_all_bytes() {
        for b in 0..=255u8 {
            let c = byte_to_unicode(b);
            assert_eq!(unicode_to_byte(c), Some(b), "Byte {b}");
        }
    }

    #[test]
    fn scanner_matches_qwen4_edge_splits() {
        let cases: &[(&str, &[&str])] = &[
            ("Hello, world!", &["Hello", ",", " world", "!"]),
            ("  hello", &[" ", " hello"]),
            ("   x", &["  ", " x"]),
            (" \n  x", &[" \n", " ", " x"]),
            ("don't", &["don", "'t"]),
            ("a'ReB", &["a", "'Re", "B"]),
            ("'lll", &["'ll", "l"]),
            ("a\u{0345}b", &["a\u{0345}b"]),
            ("\u{0301}x", &["\u{0301}x"]),
            ("123abc", &["1", "2", "3", "abc"]),
            ("!x", &["!x"]),
            ("  !", &[" ", " !"]),
            ("hello  world  ", &["hello", " ", " world", "  "]),
            ("   \r\n  !", &["   \r\n", " ", " !"]),
        ];
        for (text, expected) in cases {
            let mut got = Vec::new();
            let mut pos = 0;
            while pos < text.len() {
                let end = pre_token_end(text, pos);
                got.push(&text[pos..end]);
                pos = end;
            }
            assert_eq!(&got, expected, "Text {text:?}");
        }
    }

    #[test]
    fn pre_pattern_constant_is_qwen4() {
        assert!(QWEN4_PRE_PATTERN.contains("'[lL][lL]"));
        assert!(QWEN4_PRE_PATTERN.contains(r"\p{M}"));
        assert!(QWEN4_PRE_PATTERN.contains(r"\s+(?!\S)"));
    }

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn kv_string(out: &mut Vec<u8>, key: &str, value: &str) {
        put_str(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        put_str(out, value);
    }

    fn kv_u32(out: &mut Vec<u8>, key: &str, value: u32) {
        put_str(out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn kv_str_array(out: &mut Vec<u8>, key: &str, values: &[String]) {
        put_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            put_str(out, value);
        }
    }

    fn kv_u32_array(out: &mut Vec<u8>, key: &str, values: &[u32]) {
        put_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for &value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }

    /// Echte Dateien: gleiche IDs und gleiche Dekodierung, Marker eingeschlossen.
    #[test]
    #[ignore = "braucht beide Modelldateien"]
    fn flash_next_and_qwen4_split_alike() {
        let m = Path::new("/path/to/models");
        let q = QwenTokenizer::from_gguf(&m.join("Qwen4-353-A3B_IST/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")).unwrap();
        let f = QwenTokenizer::from_gguf(&m.join("Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")).unwrap();
        assert!(f.flash_next() && !q.flash_next());
        assert_eq!((q.vocab_size(), q.eos_token_id()), (f.vocab_size(), f.eos_token_id()));
        let text = "<|im_start|>user\nZähle: 1234, naïve Σ — 漢字かな 🙂\r\n\tfn main() { let x = 0x1F; }<|im_end|>\n<think>a</think><tool_call>\n</tool_call><tool_response>";
        for special in [true, false] { assert_eq!(q.encode(text, special), f.encode(text, special)); }
        for id in 0..q.vocab_size() as u32 { assert_eq!(q.decode(&[id]), f.decode(&[id]), "Token {id}"); }
    }

    #[test]
    fn from_gguf_reads_metadata_and_tokenizes() {
        let mut tokens: Vec<String> = (0..=255u8)
            .map(|b| byte_to_unicode(b).to_string())
            .collect();
        let ab_id = tokens.len() as u32;
        tokens.push("ab".to_string());
        let im_start = tokens.len() as u32;
        tokens.push(IM_START_TOKEN.to_string());
        let im_end = tokens.len() as u32;
        tokens.push(IM_END_TOKEN.to_string());
        let mut types = vec![1u32; tokens.len()];
        types[im_start as usize] = TYPE_CONTROL as u32;
        types[im_end as usize] = TYPE_CONTROL as u32;
        let merges = vec!["a b".to_string()];

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&6u64.to_le_bytes());
        kv_string(&mut buf, "tokenizer.ggml.model", "gpt2");
        kv_string(&mut buf, "tokenizer.ggml.pre", "qwen4");
        kv_str_array(&mut buf, "tokenizer.ggml.tokens", &tokens);
        kv_str_array(&mut buf, "tokenizer.ggml.merges", &merges);
        kv_u32_array(&mut buf, "tokenizer.ggml.token_type", &types);
        kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", im_end);

        let path = std::env::temp_dir().join(format!(
            "ikarus_tokenizer_gguf_test_{}.gguf",
            std::process::id()
        ));
        fs::write(&path, &buf).expect("Test-GGUF schreiben");
        let tok = QwenTokenizer::from_gguf(&path).expect("GGUF-Tokenizer laden");
        let _ = fs::remove_file(&path);

        assert_eq!(tok.vocab_size(), tokens.len());
        assert_eq!(tok.eos_token_id(), im_end);
        assert_eq!(tok.im_start_id(), im_start);
        assert_eq!(tok.im_end_id(), im_end);
        assert_eq!(tok.token_id("<|im_start|>"), Some(im_start));
        assert_eq!(tok.encode("ab", false), vec![ab_id]);
        let c_id = tok.token_id("c").expect("c im Vokabular");
        assert_eq!(tok.encode("abc", false), vec![ab_id, c_id]);
        assert_eq!(
            tok.encode("<|im_start|>x<|im_end|>", true),
            vec![im_start, tok.token_id("x").expect("x im Vokabular"), im_end]
        );
        assert_eq!(
            tok.decode(&tok.encode("<|im_start|>x<|im_end|>", true)),
            "<|im_start|>x<|im_end|>"
        );
        let plain = tok.encode("<|im_start|>", false);
        assert!(!plain.contains(&im_start));
    }

    #[test]
    fn missing_directory_is_an_error() {
        let path =
            std::env::temp_dir().join(format!("ikarus_tokenizer_missing_{}", std::process::id()));
        assert!(QwenTokenizer::from_dir(&path).is_err());
        assert!(QwenTokenizer::from_gguf(&path.join("x.gguf")).is_err());
    }
}
