//! Optionale HTTP-/Server-Trace-Ausgabe (`IKARUS_HTTP_TRACE=1`).
//!
//! Ergänzt den Scheduler-Step-Trace (`IKARUS_STEP_TRACE=1`) um die
//! HTTP-Sicht: Ankunft/Parsing/Submit, erste Ausgabe, Werkzeugrunde
//! und die Zuordnung zur Scheduler-Request-ID aus `submit_one`.

use crate::template::ChatMessage;
use serde_json::Value;
use std::sync::OnceLock;
use std::time::Instant;

/// Trace ist standardmäßig aus; nur `IKARUS_HTTP_TRACE=1` aktiviert sie.
pub fn enabled() -> bool {
    std::env::var_os("IKARUS_HTTP_TRACE").as_deref() == Some("1".as_ref())
}

/// Prozessweite Nanosekundenbasis für alle HTTP-Threads.
pub fn now_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Schreibt einen Trace-Datensatz als JSONL auf stderr. Keine Prompts,
/// Antworttexte, Token-IDs oder unbeschränkte Message-Inhalte.
pub fn emit(value: Value) {
    if !enabled() {
        return;
    }
    if let Ok(line) = serde_json::to_string(&value) {
        eprintln!("IKARUS_HTTP {line}");
    }
}

/// Strukturelle Metadaten: abgeschlossene Werkzeugrunden (Assistenten-
/// nachrichten mit Tool-Calls) und Assistentennachrichten. Systemtexte
/// werden nicht protokolliert; die Zuordnung erfolgt über die Request-ID.
pub fn chat_meta(messages: &[ChatMessage]) -> (u32, u32) {
    let assistant_turns = messages.iter().filter(|m| m.role == "assistant").count() as u32;
    let tool_round = messages
        .iter()
        .filter(|m| m.role == "assistant" && !m.tool_calls.is_empty())
        .count() as u32;
    (tool_round, assistant_turns)
}

/// Comparison runs only. Never emit the token IDs or the conversation text.
pub fn digest(ids: &[u32]) -> Option<String> {
    use sha2::{Digest, Sha256};
    if !enabled() || std::env::var_os("IKARUS_COMPARE_TOKENS").as_deref() != Some("1".as_ref()) {
        return None;
    }
    let mut hash = Sha256::new();
    for id in ids {
        hash.update(id.to_le_bytes());
    }
    Some(format!("{:x}", hash.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::ToolCall;

    #[test]
    fn counts_tool_rounds_without_logging_marker_text() {
        let long_marker = format!("[bench {} [unclosed", "x".repeat(100_000));
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: long_marker,
                reasoning: String::new(),
                tool_calls: Vec::new(),
            },
            ChatMessage {
                role: "user".into(),
                content: "hi".into(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning: String::new(),
                tool_calls: vec![ToolCall {
                    id: Some("c1".into()),
                    name: "read_file".into(),
                    arguments: serde_json::json!({"path": "a"}),
                }],
            },
        ];
        assert_eq!(chat_meta(&msgs), (1, 1));
    }
}
