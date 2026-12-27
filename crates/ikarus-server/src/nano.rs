//! Chat-Vorlage und Antwortformat von Mistral 5 Nano (Tekken v15). Maßgeblich ist Mistrals `mistral_common` 1.13.1 mit der
//! `tekken.json` aus dem Modell-Repo; tests/fixtures/nano_oracle.py erzeugt daraus die Sollwerte.
//!
//! Marker zählen nur als Steuertoken. Schreibt ein Nutzer oder das Modell `[TOOL_CALLS]` als Text, bleibt es Text; darum
//! liest `parse` Token-IDs und nicht die dekodierte Ausgabe.
use crate::incremental::TextGate;
use crate::template::{ChatMessage, ParsedCompletion, PromptSegment, ToolCall, ToolSpec, push_seg, python_json};
use crate::tokenizer::QwenTokenizer;
use crate::vision::{CLOSE, find_marker};
use ikarus_engine::images::Image;
use serde_json::{Value, json};

/// Stufen, die das Modell kennt. Abschalten lässt sich das Denken nicht, `off` wird zur kleinsten Stufe.
fn effort_level(effort: &str) -> &'static str {
    match effort {
        "off" | "none" | "minimal" | "low" => "low",
        "max" | "xhigh" => "max",
        _ => "high",
    }
}

fn block(s: &mut Vec<PromptSegment>, open: &str, text: &str, close: &str) {
    push_seg(s, open, true);
    content(s, text);
    push_seg(s, close, true);
}
/// Text, in dem Marker für Bilder stehen können (`vision::take_images`).
fn content(s: &mut Vec<PromptSegment>, mut text: &str) {
    while let Some((at, n)) = find_marker(text) {
        push_seg(s, &text[..at.start], false);
        s.push(PromptSegment { text: String::new(), special: true, image: Some(n) });
        text = &text[at.end..];
    }
    push_seg(s, text, false);
}
/// Mistral trennt Nachrichten mit einer Leerzeile, aber nur Text von Text.
fn join(out: &mut String, text: &str) {
    if !out.is_empty() && !text.is_empty() && !out.ends_with(CLOSE) && find_marker(text).is_none_or(|m| m.0.start > 0) { out.push_str("\n\n"); }
    out.push_str(text);
}

/// `[IMG_BREAK]` und `[IMG_END]`.
const IMAGE_ROW: u32 = 12;
const IMAGE_END: u32 = 13;
/// Token eines Bildes: Jede Reihe endet mit `[IMG_BREAK]`, die letzte mit `[IMG_END]`.
pub(crate) fn image_ids(image: &Image) -> Vec<u32> {
    let ids: Vec<u32> = image.ids().collect();
    let mut out: Vec<u32> = ids.chunks(image.cols()).flat_map(|r| r.iter().copied().chain([IMAGE_ROW])).collect();
    if let Some(last) = out.last_mut() { *last = IMAGE_END; }
    out
}

/// Ein Werkzeug, wie Mistral es ausschreibt: genau diese drei Felder, fehlende leer.
fn tool_json(t: &ToolSpec) -> String {
    let v: Value = serde_json::from_str(&t.openai_json).unwrap_or_default();
    let f = |key: &str, empty: Value| v["function"].get(key).filter(|v| !v.is_null()).cloned().unwrap_or(empty);
    python_json(&json!({"type": "function", "function": {"name": t.name, "description": f("description", json!("")), "parameters": f("parameters", json!({}))}}))
}

/// Aufeinanderfolgende Nachrichten einer Rolle werden ein Zug, ihre Texte mit Leerzeile verbunden. Werkzeuge und Stufe
/// stehen vor dem ersten Nutzerzug. Endet das Gespräch mit dem Assistenten, bleibt dessen Zug offen (Mistrals `prefix`).
pub fn render(effort: &str, messages: &[ChatMessage], tools: &[ToolSpec]) -> Vec<PromptSegment> {
    let mut segs = Vec::with_capacity(messages.len() * 4 + 12);
    let s = &mut segs;
    let role = |m: &ChatMessage| match m.role.as_str() { "developer" | "system" => 0, "assistant" => 1, "tool" => 2, _ => 3 };
    push_seg(s, "<s>", true);
    let (mut rest, mut settings) = (messages, false);
    while let Some(first) = rest.first() {
        let kind = role(first);
        let (turn, next) = rest.split_at(rest.iter().take_while(|m| role(m) == kind).count());
        rest = next;
        match kind {
            0 => for m in turn { block(s, "[SYSTEM_PROMPT]", &m.content, "[/SYSTEM_PROMPT]"); },
            2 => for m in turn { block(s, "[TOOL_RESULTS]", &m.content, "[/TOOL_RESULTS]"); },
            1 => {
                let mut text = String::new();
                let plain = turn.iter().all(|m| m.reasoning.is_empty());
                for m in turn {
                    if !m.reasoning.is_empty() {
                        push_seg(s, std::mem::take(&mut text), false);
                        block(s, "[THINK]", &m.reasoning, "[/THINK]");
                    }
                    join(&mut text, &m.content);
                }
                // Mistral kürzt Leerzeichen am Ende nur in Zügen ohne Denkblock.
                content(s, if plain { text.trim_end_matches(' ') } else { &text });
                for call in turn.iter().flat_map(|m| &m.tool_calls) {
                    push_seg(s, "[TOOL_CALLS]", true);
                    push_seg(s, &call.name, false);
                    push_seg(s, "[ARGS]", true);
                    push_seg(s, python_json(&call.arguments), false);
                }
                if !next.is_empty() { push_seg(s, "</s>", true); }
            }
            _ => {
                if !std::mem::replace(&mut settings, true) {
                    if !tools.is_empty() {
                        block(s, "[AVAILABLE_TOOLS]", &format!("[{}]", tools.iter().map(tool_json).collect::<Vec<_>>().join(", ")), "[/AVAILABLE_TOOLS]");
                    }
                    block(s, "[MODEL_SETTINGS]", &format!("{{\"reasoning_effort\": \"{}\"}}", effort_level(effort)), "[/MODEL_SETTINGS]");
                }
                let mut text = String::new();
                for m in turn { join(&mut text, &m.content); }
                // Ein einzelnes Bild am Ende schreibt Mistral vor den Text.
                if let Some((at, _)) = find_marker(&text) && at.end == text.len() { text = format!("{}{}", &text[at.start..], &text[..at.start]); }
                block(s, "[INST]", &text, "[/INST]");
            }
        }
    }
    segs
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mark { Think, EndThink, Call, Args }

/// Token-IDs der Marker in einer Antwort.
#[derive(Clone, Copy)]
pub(crate) struct Marks([(u32, Mark); 4]);

impl Marks {
    /// None für jedes andere Modell.
    pub(crate) fn of(tok: &QwenTokenizer) -> Option<Self> {
        if !tok.nano() { return None; }
        let id = |t| tok.token_id(t);
        Some(Self([(id("[THINK]")?, Mark::Think), (id("[/THINK]")?, Mark::EndThink), (id("[TOOL_CALLS]")?, Mark::Call), (id("[ARGS]")?, Mark::Args)]))
    }
    pub(crate) fn get(&self, id: u32) -> Option<Mark> { self.0.iter().find(|m| m.0 == id).map(|m| m.1) }
}

/// Zerlegt `[THINK]…[/THINK]Text[TOOL_CALLS]name[ARGS]{json}`. Ein unvollständiger Aufruf bleibt sichtbarer Text und wird nie
/// ausgeführt.
pub(crate) fn parse(tok: &QwenTokenizer, marks: &Marks, ids: &[u32], stops: &[String]) -> (ParsedCompletion, Option<String>) {
    let mut out = ParsedCompletion::default();
    let (mut at, mut start, mut thinking, mut hit) = (0, 0, false, None);
    let mark = |i: usize| ids.get(i).and_then(|&id| marks.get(id));
    let run = |from: usize| from + ids[from..].iter().take_while(|&&id| marks.get(id).is_none()).count();
    while at < ids.len() {
        let text = match mark(at) {
            Some(Mark::Think) => { thinking = true; at += 1; continue; }
            Some(Mark::EndThink) => { thinking = false; at += 1; continue; }
            Some(Mark::Call) => {
                thinking = false;
                let name_end = run(at + 1);
                let end = if mark(name_end) == Some(Mark::Args) { run(name_end + 1) } else { name_end };
                let name = tok.decode(&ids[at + 1..name_end]).trim().to_string();
                let args = tok.decode(&ids[(name_end + 1).min(end)..end]);
                let mut json = serde_json::Deserializer::from_str(&args).into_iter::<Value>();
                let call = json.next().and_then(Result::ok).filter(|v| v.is_object() && !name.is_empty());
                let from = std::mem::replace(&mut at, end);
                match call {
                    Some(arguments) => {
                        out.tool_calls.push(ToolCall { id: None, name, arguments });
                        start = out.content.len();
                        args[json.byte_offset()..].to_string()
                    }
                    None => tok.decode(&ids[from..end]),
                }
            }
            // `[ARGS]` ohne Aufruf ist kein Format, das Modell hat es dann als Text gemeint.
            Some(Mark::Args) => { at += 1; "[ARGS]".into() }
            None => { let end = run(at); tok.decode(&ids[std::mem::replace(&mut at, end)..end]) }
        };
        if thinking { out.reasoning.push_str(&text); continue; }
        out.content.push_str(&text);
        if !stops.is_empty() {
            let mut gate = TextGate::new(stops);
            let safe = gate.feed(&out.content[start..]).len();
            if gate.hit.is_some() { out.content.truncate(start + safe); hit = gate.hit; break; }
        }
    }
    out.content = out.content.trim().to_string();
    (out, hit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::incremental::{Part, Preview};
    use crate::template::{encode_chat_prompt, openai_messages, openai_tools};

    const GGUF: &str = "/path/to/models/mistral-5-nano/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf";
    fn tokenizer() -> QwenTokenizer { QwenTokenizer::from_gguf(std::path::Path::new(&std::env::var("IKARUS_NANO_GGUF").unwrap_or(GGUF.into()))).unwrap() }
    /// `IKARUS_NANO_CHATS` nennt einen größeren Satz aus nano_oracle.py.
    fn chats() -> Vec<Value> {
        let text = match std::env::var("IKARUS_NANO_CHATS") { Ok(p) => std::fs::read_to_string(p).unwrap(), Err(_) => include_str!("../tests/fixtures/nano_chats.json").into() };
        let v: Value = serde_json::from_str(&text).unwrap();
        v["chats"].as_array().unwrap().clone()
    }
    fn read(c: &Value) -> (String, Vec<ChatMessage>, Vec<ToolSpec>) {
        (c["effort"].as_str().unwrap_or("high").into(), openai_messages(&c["messages"]).unwrap(), openai_tools(&c["tools"]).unwrap())
    }
    fn ids(c: &Value) -> Vec<u32> { c["ids"].as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect() }

    #[test]
    fn text_equals_mistral_common() {
        let all = chats();
        assert!(all.len() >= 40);
        for c in &all {
            let (effort, m, t) = read(c);
            let segs = render(&effort, &m, &t);
            assert_eq!(segs.iter().map(|s| s.text.as_str()).collect::<String>(), c["text"].as_str().unwrap(), "{}", c["name"]);
        }
    }

    #[test]
    #[ignore = "braucht die Modelldatei"]
    fn ids_equal_mistral_common() {
        let (tok, all) = (tokenizer(), chats());
        for c in &all {
            let (effort, m, t) = read(c);
            assert_eq!(encode_chat_prompt(&tok, &effort, &m, &t), ids(c), "{}", c["name"]);
        }
        eprintln!("{} Gespräche gleich", all.len());
    }

    /// Bilder an jeder Stelle, die Mistral zulässt. Sollwerte: nano_oracle.py, Bildzeilen dort `[IMG]` (10).
    #[test]
    #[ignore = "braucht die Modelldatei"]
    fn pictures_equal_mistral_common() {
        let tok = tokenizer();
        let all: Value = serde_json::from_str(include_str!("../tests/fixtures/nano_images.json")).unwrap();
        for c in all["chats"].as_array().unwrap() {
            let v = crate::vision::Vision::new(4096, true).unwrap();
            let (body, images) = crate::vision::take_images(c, Some(&v)).unwrap();
            let (effort, m, t) = read(&body);
            let got: Vec<u32> = crate::template::encode_chat_prompt_with(&tok, &effort, &m, &t, &images).into_iter().map(|id| if ikarus_engine::images::is_image(id) { 10 } else { id }).collect();
            assert!(got == ids(c), "{}: {got:?} statt {:?}", c["name"], ids(c));
        }
    }

    /// Was Mistral als Zug des Assistenten schreibt, liest der Parser zurück.
    #[test]
    #[ignore = "braucht die Modelldatei"]
    fn replies_round_trip() {
        let tok = tokenizer();
        let (marks, mut n, mut calls) = (Marks::of(&tok).unwrap(), 0, 0);
        for c in &chats() {
            let (effort, m, t) = read(c);
            for i in 1..m.len() {
                if m[i].role != "assistant" || m[i - 1].role == "assistant" { continue; }
                let (before, with) = (encode_chat_prompt(&tok, &effort, &m[..i], &t), encode_chat_prompt(&tok, &effort, &m[..=i], &t));
                assert!(with.starts_with(&before));
                let (p, _) = parse(&tok, &marks, &with[before.len()..], &[]);
                assert_eq!((&p.reasoning, p.content.as_str()), (&m[i].reasoning, m[i].content.trim()));
                let want: Vec<_> = m[i].tool_calls.iter().map(|c| ToolCall { id: None, ..c.clone() }).collect();
                assert_eq!(p.tool_calls, want);
                n += 1;
                calls += want.len();
            }
        }
        assert!(n > 10 && calls > 5);
        eprintln!("{n} Antworten, {calls} Aufrufe");
    }

    #[test]
    #[ignore = "braucht die Modelldatei"]
    fn broken_replies_stay_text() {
        let tok = tokenizer();
        let marks = Marks::of(&tok).unwrap();
        let run = |s: &str, stops: &[&str]| parse(&tok, &marks, &tok.encode(s, true), &stops.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        for bad in ["[TOOL_CALLS]f[ARGS]{\"a\": ", "[TOOL_CALLS]f", "[TOOL_CALLS]", "[TOOL_CALLS][ARGS]{}", "[TOOL_CALLS]f[ARGS]3", "[TOOL_CALLS]f[ARGS]", "[ARGS]"] {
            let (p, _) = run(&format!("x {bad}"), &[]);
            assert!(p.tool_calls.is_empty());
            assert_eq!(p.content, format!("x {bad}").trim());
        }
        let (p, _) = run("[TOOL_CALLS]f[ARGS]{\"a\": 1} mehr[TOOL_CALLS]g[ARGS]{}", &[]);
        assert_eq!((p.tool_calls.len(), p.content.as_str()), (2, "mehr"));
        assert_eq!(run("[THINK]offen", &[]).0.reasoning, "offen");
        // Derselbe Text aus gewöhnlichen Token ist kein Aufruf.
        let (p, _) = parse(&tok, &marks, &tok.encode("[THINK]a[/THINK][TOOL_CALLS]f[ARGS]{}", false), &[]);
        assert_eq!((p.tool_calls.len(), p.content.as_str(), p.reasoning.as_str()), (0, "[THINK]a[/THINK][TOOL_CALLS]f[ARGS]{}", ""));
        let (p, hit) = run("[THINK]END[/THINK]ab END cd[TOOL_CALLS]f[ARGS]{}", &["END"]);
        assert_eq!((p.content.as_str(), p.reasoning.as_str(), p.tool_calls.len(), hit.as_deref()), ("ab", "END", 0, Some("END")));
    }

    /// Der Strom zeigt nie etwas, das der Endparser anders sieht; auch bei zerrissenen Zeichen und Markern an falscher Stelle.
    #[test]
    #[ignore = "braucht die Modelldatei"]
    fn stream_is_a_prefix_of_the_reply() {
        let tok = tokenizer();
        let marks = Marks::of(&tok).unwrap();
        let mut parts: Vec<Vec<u32>> = marks.0.iter().map(|m| vec![m.0]).collect();
        for s in ["Hallo Welt", " ", "\n\n", "f", "{\"a\": 1}", "{", "<think>", "</think>\n", "<tool_call>", "E", "ND", "🧵", "END x"] { parts.push(tok.encode(s, false)); }
        for b in [0xF0u8, 0x9F, 0xA7, 0xB5, 0xFF] { parts.push((1000..262_144).filter(|&i| tok.decode_token_bytes(i) == [b]).take(1).collect()); }
        let (mut seed, mut shown, mut hits) = (1u64, 0, 0);
        let mut next = |n: usize| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as usize % n };
        for round in 0..40_000 {
            let ids: Vec<u32> = (0..next(12)).flat_map(|_| parts[next(parts.len())].clone()).collect();
            let stops: Vec<String> = if round % 2 == 0 { vec![] } else { vec!["END".into()] };
            let mut p = Preview::nano();
            p.gate = TextGate::new(&stops);
            let mut out = [String::new(), String::new()];
            let mut used = 0;
            for &id in &ids {
                used += 1;
                match marks.get(id) {
                    Some(m) => p.mark(m),
                    None => p.push(&tok.decode_token_bytes(id), |k, s| { out[(k == Part::Text) as usize].push_str(s); Ok::<_, ()>(()) }).unwrap(),
                }
                if p.gate.hit.is_some() { break; }
            }
            let (parsed, hit) = parse(&tok, &marks, &ids[..used], &stops);
            if p.gate.hit.is_some() { assert_eq!(p.gate.hit, hit); hits += 1; }
            let (r, t) = p.remaining(&parsed).unwrap_or_else(|| panic!("{out:?} {parsed:?} {:?}", tok.decode(&ids)));
            shown += out[0].len() + out[1].len();
            assert_eq!((out[0].clone() + r, out[1].clone() + t), (parsed.reasoning.clone(), parsed.content.clone()));
        }
        assert!(shown > 100_000 && hits > 500, "{shown} {hits}");
    }
}
