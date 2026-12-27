//! End-to-End-Protokolltest auf CPU: echter Qwen4-Tokenizer + Fake-Graph, der
//! eine vorgegebene Tokenfolge ausgibt. Prüft OpenAI- und Anthropic-Routen,
//! SSE-Ereignisse und Tool-Use-Konvertierung ohne B70/GPU.
//! Läuft nur, wenn der Tokenizer-Pfad vorhanden ist (sonst sauber übersprungen).

use ikarus_adapter::{Adapter, DraftSource, Graph, Row, VerifyGraph};
use ikarus_server::api::ServerConfig;
use ikarus_server::backend::spawn_backend;
use ikarus_server::http::start_server;
use ikarus_server::tokenizer::QwenTokenizer;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

const TOK_DIR: &str =
    "/path/to/qwen4-tokenizer";

struct FakeGraph {
    slots: usize,
    chunk: usize,
    context: usize,
    script: Vec<u32>,
    states: Vec<Vec<u32>>,
    produced: Vec<usize>,
    logit_len: usize,
    gate: Option<Gate>,
}

// Scripts supply the target winners only. Lookup proposals come from
// the real per-request index in the adapter.
impl VerifyGraph for FakeGraph {
    fn draft_ids(&mut self, _: usize, _: usize, _: u32, _: usize) -> Result<Vec<u32>, String> {
        unreachable!()
    }
    fn winners(&mut self, i: usize, pos: usize, ids: &[u32]) -> Result<Vec<u32>, String> {
        assert_eq!(self.states[i].len(), pos);
        Ok((0..ids.len())
            .map(|j| self.script.get(self.produced[i] + j).copied().unwrap_or(0))
            .collect())
    }
    fn keep_rows(&mut self, i: usize, n: usize) -> Result<(), String> {
        let start = self.produced[i] - 1;
        self.states[i].extend_from_slice(&self.script[start..start + n]);
        self.produced[i] += n;
        if let Some(g) = &self.gate {
            if start + 1 < 10 && self.produced[i] > 10 {
                eprintln!("verify span {}..{}", start + 1, self.produced[i]);
                g.kept.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
        Ok(())
    }
    fn discard_rows(&mut self, _: usize) -> Result<(), String> {
        Ok(())
    }
}

impl Graph for FakeGraph {
    fn verifier(&mut self) -> Option<&mut dyn VerifyGraph> {
        Some(self)
    }
    type Snapshot = ();
    fn shape(&self) -> (usize, usize, usize) {
        (self.slots, self.context, self.chunk)
    }
    fn step(
        &mut self,
        slot: usize,
        start: usize,
        ids: &[u32],
        last: bool,
    ) -> Result<Option<Row>, String> {
        if start == 0 {
            self.states[slot].clear();
            self.produced[slot] = 0;
        }
        if self.states[slot].len() != start {
            return Err(format!(
                "slot {slot}: start {start}, state {}",
                self.states[slot].len()
            ));
        }
        self.states[slot].extend_from_slice(ids);
        if !last {
            return Ok(None);
        }
        let idx = self.produced[slot];
        if let Some(g) = &self.gate {
            g.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if idx == g.pause_at && !g.used.swap(true, std::sync::atomic::Ordering::SeqCst) {
                g.entered.send(()).unwrap();
                g.resume
                    .recv_timeout(Duration::from_secs(10))
                    .expect("release test gate");
            }
        }
        self.produced[slot] += 1;
        let token = *self.script.get(idx).ok_or("script exhausted")?;
        let mut logits = vec![0.0f32; self.logit_len];
        logits[token as usize] = 10.0;
        Ok(Some(Row {
            logits,
            hidden: vec![0.0; 4],
        }))
    }
}

fn tokenizer() -> Option<QwenTokenizer> {
    if !std::path::Path::new(TOK_DIR).exists() {
        eprintln!("Tokenizer-Verzeichnis fehlt; Test übersprungen");
        return None;
    }
    Some(QwenTokenizer::from_dir(std::path::Path::new(TOK_DIR)).expect("Tokenizer"))
}

fn start(tokenizer: QwenTokenizer, script_text: &str, special: bool) -> String {
    start_mode(tokenizer, script_text, special, false)
}
fn start_mode(tokenizer: QwenTokenizer, script_text: &str, special: bool, verify: bool) -> String {
    let script_ids = tokenizer.encode(script_text, special);
    start_ids(tokenizer, script_ids, verify, 1, None)
}

struct Gate {
    pause_at: usize,
    entered: std::sync::mpsc::Sender<()>,
    resume: std::sync::mpsc::Receiver<()>,
    used: std::sync::atomic::AtomicBool,
    kept: Arc<std::sync::atomic::AtomicUsize>,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

fn start_ids(
    tokenizer: QwenTokenizer,
    script_ids: Vec<u32>,
    verify: bool,
    slots: usize,
    gate: Option<Gate>,
) -> String {
    let eos = tokenizer.eos_token_id();
    let mut script = script_ids;
    script.push(eos);
    let logit_len = script.iter().copied().max().unwrap_or(0) as usize + 1;
    let context = if script.len() > 512 { 2048 } else { 512 };
    let backend = spawn_backend(slots, context, 64, "test-model".into(), move || {
        let graph = FakeGraph {
            slots,
            chunk: 64,
            context,
            script,
            states: vec![Vec::new(); slots],
            produced: vec![0; slots],
            gate,
            logit_len,
        };
        let adapter = Adapter::new(graph)
            .map_err(|e| e.to_string())?
            .with_batching(true);
        if verify {
            adapter
                .with_verification(DraftSource::Lookup, 3)
                .map_err(String::from)
        } else {
            Ok(adapter)
        }
    })
    .expect("backend");
    backend.enable_monitor("Test".into());
    let cfg = ServerConfig {
        model: "test-model".into(),
        api_key: None,
        context_limit: context,
        default_max_tokens: 64, vision: None
    };
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let (addr, _handle) =
        start_server(listener, backend, Arc::new(tokenizer), cfg).expect("server");
    addr.to_string()
}

fn request(addr: &str, method: &str, path: &str, body: Option<&Value>) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let b = body
        .map(|v| serde_json::to_string(v).unwrap())
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        b.len(),
        b
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    out
}

fn body_json(resp: &str) -> Value {
    let (_, body) = resp.split_once("\r\n\r\n").expect("header/body");
    serde_json::from_str(body).unwrap()
}

#[test]
fn openai_and_anthropic_protocol_roundtrip() {
    let Some(tok) = tokenizer() else { return };
    let addr = start(tok, "Hallo Welt", false);
    // sanity health route
    let health = request(&addr, "GET", "/health", None);
    assert!(health.starts_with("HTTP/1.1 200"), "{health}");

    let openai = request(
        &addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({
            "model":"test-model",
            "messages":[{"role":"user","content":"Hi"}],
            "max_tokens":16,
            "temperature":0.0
        })),
    );
    assert!(openai.starts_with("HTTP/1.1 200"), "{openai}");
    let v = body_json(&openai);
    assert_eq!(v["choices"][0]["message"]["content"], "Hallo Welt", "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() > 0);

    let anthropic = request(
        &addr,
        "POST",
        "/v1/messages",
        Some(&json!({
            "model":"test-model",
            "system":"Du bist ein Test.",
            "messages":[{"role":"user","content":[{"type":"text","text":"Hi"}]}],
            "max_tokens":16
        })),
    );
    assert!(anthropic.starts_with("HTTP/1.1 200"), "{anthropic}");
    let v = body_json(&anthropic);
    assert_eq!(v["type"], "message");
    assert_eq!(v["content"][0]["text"], "Hallo Welt", "{v}");
    assert_eq!(v["stop_reason"], "end_turn");

    let stream_resp = request(
        &addr,
        "POST",
        "/v1/messages?beta=true",
        Some(&json!({
            "model":"test-model",
            "messages":[{"role":"user","content":"Hi"}],
            "max_tokens":16,
            "stream":true
        })),
    );
    assert!(
        stream_resp.contains("event: message_start"),
        "{stream_resp}"
    );
    assert!(stream_resp.contains("\"text_delta\""), "{stream_resp}");
    assert!(stream_resp.contains("event: message_stop"), "{stream_resp}");
    assert!(stream_resp.contains("Hallo"), "{stream_resp}");

    let count = request(
        &addr,
        "POST",
        "/v1/messages/count_tokens",
        Some(&json!({
            "model":"test-model",
            "messages":[{"role":"user","content":"Hi"}]
        })),
    );
    assert!(count.starts_with("HTTP/1.1 200"), "{count}");
    assert!(body_json(&count)["input_tokens"].as_u64().unwrap() > 0);
}

#[test]
fn anthropic_and_openai_tool_call_conversion() {
    let Some(tok) = tokenizer() else { return };
    let script = "<tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/x.rs\n</parameter>\n</function>\n</tool_call>";
    let addr = start(tok, script, true);
    let tool = json!({
        "name":"read_file",
        "description":"Read a file",
        "input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}
    });
    let anthropic = request(
        &addr,
        "POST",
        "/v1/messages",
        Some(&json!({
            "model":"test-model",
            "messages":[{"role":"user","content":"Lies /tmp/x.rs"}],
            "tools":[tool],
            "max_tokens":128
        })),
    );
    assert!(anthropic.starts_with("HTTP/1.1 200"), "{anthropic}");
    let v = body_json(&anthropic);
    assert_eq!(v["stop_reason"], "tool_use", "{v}");
    let m = body_json(&request(&addr, "GET", "/api/monitor", None));
    assert!(
        m["requests"][0]["tool_calls_json"]
            .as_str()
            .unwrap()
            .contains("read_file")
    );
    assert_eq!(v["content"][0]["type"], "tool_use", "{v}");
    assert_eq!(v["content"][0]["name"], "read_file");
    assert_eq!(v["content"][0]["input"]["path"], "/tmp/x.rs");

    let openai = request(
        &addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({
            "model":"test-model",
            "messages":[{"role":"user","content":"Lies /tmp/x.rs"}],
            "tools":[{
                "type":"function",
                "function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}
            }],
            "max_tokens":128
        })),
    );
    assert!(openai.starts_with("HTTP/1.1 200"), "{openai}");
    let v = body_json(&openai);
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
    assert_eq!(
        v["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "read_file"
    );
}

#[test]
fn lookup_keeps_http_output_and_usage_through_rejection_and_eos() {
    let script = "ab cd ef gh ".repeat(4) + "ab Ende";
    let mut results = Vec::new();
    for verify in [false, true] {
        let Some(tok) = tokenizer() else { return };
        let addr = start_mode(tok, &script, false, verify);
        let response = request(
            &addr,
            "POST",
            "/v1/chat/completions",
            Some(&json!({
                "model":"test-model","messages":[{"role":"user","content":"Hi"}],
                "max_tokens":64,"temperature":0.0
            })),
        );
        let value = body_json(&response);
        assert_eq!(value["choices"][0]["message"]["content"], script);
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
        results.push(value["usage"].clone());
    }
    assert_eq!(results[0], results[1]);
}

fn open_completion(addr: &str, body: Value) -> TcpStream {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let b = body.to_string();
    write!(stream,"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",b.len()).unwrap();
    stream
}

fn gate(
    pause_at: usize,
) -> (
    Gate,
    std::sync::mpsc::Receiver<()>,
    std::sync::mpsc::Sender<()>,
) {
    let (entered, wait) = std::sync::mpsc::channel();
    let (release, resume) = std::sync::mpsc::channel();
    (
        Gate {
            pause_at,
            entered,
            resume,
            used: false.into(),
            kept: Arc::new(0.into()),
            calls: Arc::new(0.into()),
        },
        wait,
        release,
    )
}

#[test]
fn incremental_text_before_second_model_output() {
    let Some(tok) = tokenizer() else { return };
    let ids = tok.encode("Hello again!", false);
    let first = tok.decode(&ids[..1]);
    assert!(!first.trim().is_empty());
    let (gate, wait, release) = gate(1);
    let addr = start_ids(tok, ids, false, 1, Some(gate));
    let mut stream = open_completion(
        &addr,
        json!({"prompt":"test","stream":true,"max_tokens":16}),
    );
    wait.recv_timeout(Duration::from_secs(5)).unwrap();
    let mut response = Vec::new();
    while !String::from_utf8_lossy(&response).contains(&format!("\"text\":\"{first}\"")) {
        let mut buf = [0; 4096];
        let n = stream.read(&mut buf).unwrap();
        assert_ne!(n, 0);
        response.extend(&buf[..n]);
        assert!(response.len() < 4096);
    }
    assert!(!String::from_utf8_lossy(&response).contains("[DONE]"));
    let live = body_json(&request(&addr, "GET", "/api/monitor", None));
    assert_eq!(live["active_slots"], 1);
    assert_eq!(live["requests"][0]["completion_tokens"], 1);
    release.send(()).unwrap();
    stream.read_to_end(&mut response).unwrap();
    assert!(
        String::from_utf8(response)
            .unwrap()
            .ends_with("data: [DONE]\n\n")
    );
}

#[test]
fn close_before_first_token_cancels_only_that_request() {
    use std::sync::atomic::Ordering;
    let Some(tok) = tokenizer() else { return };
    let ids = tok.encode("Hello again!", false);
    let count = ids.len() + 1;
    let (gate, wait, release) = gate(0);
    let calls = gate.calls.clone();
    let addr = start_ids(tok, ids, false, 1, Some(gate));
    let mut stream = open_completion(
        &addr,
        json!({"prompt":"first","stream":true,"max_tokens":16}),
    );
    wait.recv_timeout(Duration::from_secs(5)).unwrap();
    // Read a single byte then close with unread headers (TCP reset).
    stream.read_exact(&mut [0]).unwrap();
    drop(stream);
    std::thread::sleep(Duration::from_millis(650));
    release.send(()).unwrap();
    let next = request(
        &addr,
        "POST",
        "/v1/completions",
        Some(&json!({"prompt":"next","max_tokens":16})),
    );
    assert_eq!(body_json(&next)["choices"][0]["text"], "Hello again!");
    assert_eq!(calls.load(Ordering::SeqCst), 1 + count);
    let m = body_json(&request(&addr, "GET", "/api/monitor", None));
    assert_eq!(m["active_slots"], 0);
    assert_eq!(m["requests"][1]["status"], "cancelled");
}

fn data_events(response: &str) -> Vec<Value> {
    response
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|l| *l != "[DONE]")
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn b1_b8_sse_matches_json_utf8_and_multitoken_stop() {
    for width in [1, 8] {
        let Some(tok) = tokenizer() else { return };
        let mut script = tok.encode("Zürich 👋 中文", false);
        let stop = "STOP END 12345";
        let delimiter = tok.encode(stop, false);
        assert!(delimiter.len() > 1);
        script.extend(delimiter);
        script.extend(tok.encode("never", false));
        let addr = start_ids(tok, script, false, width, None);
        let barrier = Arc::new(std::sync::Barrier::new(width));
        std::thread::scope(|scope| {
            for i in 0..width {
                let addr = &addr;
                let barrier = barrier.clone();
                scope.spawn(move||{
                    let mut body=json!({"prompt":format!("P{i}"),"max_tokens":48,"stop":[stop],"stream":true});
                    barrier.wait();
                    let response=request(addr,"POST","/v1/completions",Some(&body));
                    assert_eq!(response.matches("[DONE]").count(),1);
                    let text:String=data_events(&response).iter().map(|v|v["choices"][0]["text"].as_str().unwrap()).collect();
                    assert_eq!(text,"Zürich 👋 中文");
                    body["stream"]=false.into();
                    let value=body_json(&request(addr,"POST","/v1/completions",Some(&body)));
                    assert_eq!(value["choices"][0]["text"],text);
                });
            }
        });
    }
}

#[test]
fn eos_keeps_unfinished_stop_prefix() {
    let Some(tok) = tokenizer() else { return };
    let mut ids = tok.encode("A ", false);
    let mut prefix = tok.encode("STOP END 12345", false);
    prefix.pop();
    assert!(!prefix.is_empty());
    ids.extend(prefix);
    let expected = tok.decode(&ids);
    let addr = start_ids(tok, ids, false, 1, None);
    let response = request(
        &addr,
        "POST",
        "/v1/completions",
        Some(&json!({"prompt":"Hi","stop":"STOP END 12345","stream":true,"max_tokens":64})),
    );
    let text: String = data_events(&response)
        .iter()
        .map(|v| v["choices"][0]["text"].as_str().unwrap())
        .collect();
    assert_eq!(text, expected);
}

#[test]
fn streamed_tool_and_reasoning_match_final_parser() {
    let Some(tok) = tokenizer() else { return };
    let addr = start(
        tok,
        "<think>Plan</think>\nHi 👋 <tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/x.rs\n</parameter>\n</function>\n</tool_call>",
        true,
    );
    for path in ["/v1/messages", "/v1/chat/completions"] {
        let mut body = json!({"messages":[{"role":"user","content":"Hi"}],"model":"test-model","max_tokens":128,"stream":true,"thinking":{"type":"enabled"},"enable_thinking":true});
        let response = request(&addr, "POST", path, Some(&body));
        let events = data_events(&response);
        assert!(!response.contains("<tool_call>"), "{response}");
        body["stream"] = false.into();
        let value = body_json(&request(&addr, "POST", path, Some(&body)));
        if path == "/v1/messages" {
            let delta = |key: &str| {
                events
                    .iter()
                    .filter_map(|v| v["delta"][key].as_str())
                    .collect::<String>()
            };
            assert_eq!(delta("thinking"), "Plan", "{response}");
            assert_eq!(delta("text"), "Hi 👋");
            assert_eq!(
                serde_json::from_str::<Value>(&delta("partial_json")).unwrap(),
                value["content"][2]["input"]
            );
            assert_eq!(events.last().unwrap()["type"], "message_stop");
            assert_eq!(
                events
                    .iter()
                    .filter(|v| v["type"] == "content_block_stop")
                    .count(),
                3
            );
        } else {
            let delta = |key: &str| {
                events
                    .iter()
                    .filter_map(|v| v["choices"][0]["delta"][key].as_str())
                    .collect::<String>()
            };
            assert_eq!(delta("reasoning_content"), "Plan", "{response}");
            assert_eq!(delta("content"), "Hi 👋");
            let tools: Vec<_> = events
                .iter()
                .filter_map(|v| v["choices"][0]["delta"]["tool_calls"].as_array())
                .flatten()
                .collect();
            assert_eq!(tools.len(), 1);
            assert_eq!(
                tools[0]["function"],
                value["choices"][0]["message"]["tool_calls"][0]["function"]
            );
            assert_eq!(
                events.last().unwrap()["choices"][0]["finish_reason"],
                "tool_calls"
            );
        }
    }
}

#[test]
fn http_half_close_still_receives_json() {
    let Some(tok) = tokenizer() else { return };
    let ids = tok.encode("Finished", false);
    let (gate, wait, release) = gate(0);
    let addr = start_ids(tok, ids, false, 1, Some(gate));
    let mut stream = open_completion(&addr, json!({"prompt":"Hi","stream":false,"max_tokens":16}));
    stream.shutdown(std::net::Shutdown::Write).unwrap();
    wait.recv_timeout(Duration::from_secs(5)).unwrap();
    std::thread::sleep(Duration::from_millis(450));
    release.send(()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    assert_eq!(body_json(&response)["choices"][0]["text"], "Finished");
}
#[test]
fn multi_token_stop_hides_only_a_complete_match() {
    for verify in [false, true] {
        let Some(tok) = tokenizer() else { return };
        let stop = " Welt Ende";
        let script = "Hallo Welt Ende";
        let ids = tok.encode(stop, false);
        assert!(ids.len() >= 2 && tok.encode(script, false).ends_with(&ids));
        let addr = start_mode(tok, script, false, verify);
        for (limit, marker, expected) in [
            (16, stop, "Hallo"),
            (16, " Welt Ende weiter", script),
            (1, stop, "Hallo"),
        ] {
            let reply = request(
                &addr,
                "POST",
                "/v1/chat/completions",
                Some(&json!({
                    "messages":[{"role":"user","content":"Hi"}],
                    "max_tokens":limit, "temperature":0.0, "stop":[marker]
                })),
            );
            let v = body_json(&reply);
            assert_eq!(v["choices"][0]["message"]["content"], expected, "{v}");
        }
    }
}

#[test]
fn r3_partial_token_reference() {
    let Some(tok) = tokenizer() else { return };
    assert_eq!(tok.encode("Hello world", false).len(), 2);
    let addr = start(tok, "Hello world", false);
    let reply = request(
        &addr,
        "POST",
        "/v1/completions",
        Some(&json!({"prompt":"P","max_tokens":16,"stop":"ello"})),
    );
    assert_eq!(body_json(&reply)["choices"][0]["text"], "H");
}
/// A text stop ends the request early. The answer still has to say how much of the prompt came from the cache.
#[test]
fn text_stop_reports_the_cached_prompt() {
    let prompt = "one two three four five six seven eight".repeat(16);
    // The second prompt continues the first one, so its beginning is still in the slot.
    let usage = |stop: Option<&str>| {
        let addr = start(tokenizer()?, "Hello world", false);
        let ask = |mut body: Value| {
            body["prompt"] = format!("{prompt}{}", body["prompt"].as_str().unwrap()).into();
            body_json(&request(&addr, "POST", "/v1/completions", Some(&body)))["usage"].clone()
        };
        ask(json!({"prompt":"","max_tokens":1}));
        let mut body = json!({"prompt":" nine ten","max_tokens":16});
        if let Some(stop) = stop { body["stop"] = stop.into(); }
        Some(ask(body))
    };
    let (Some(full), Some(stopped)) = (usage(None), usage(Some("ello"))) else { return };
    assert!(full["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 0, "{full}");
    assert_eq!(stopped["prompt_tokens_details"], full["prompt_tokens_details"]);
    assert_eq!(stopped["prompt_tokens"], full["prompt_tokens"]);
}
#[test]
fn r3_internal_cancel_releases_slot_before_next_request() {
    let Some(tok) = tokenizer() else { return };
    let ids = tok.encode("Hello world again!", false);
    let n = ids.len() + 1;
    let (g, _wait, resume) = gate(1);
    let calls = g.calls.clone();
    let addr = start_ids(tok, ids, false, 1, Some(g));
    let mut stream = open_completion(
        &addr,
        json!({"prompt":"P","max_tokens":16,"stop":"ello","stream":true}),
    );
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 200"));
    assert_eq!(response.matches("[DONE]").count(), 1);
    assert_eq!(
        data_events(&response).last().unwrap()["choices"][0]["finish_reason"],
        "stop"
    );
    resume.send(()).unwrap();
    let next = body_json(&request(
        &addr,
        "POST",
        "/v1/completions",
        Some(&json!({"prompt":"next","max_tokens":16})),
    ));
    assert_eq!(next["choices"][0]["text"], "Hello world again!");
    assert!((1..=2).contains(&(calls.load(std::sync::atomic::Ordering::SeqCst) - n)));
}

#[test]
fn r3_verify_kept_past_stop_is_invisible() {
    for width in [1, 8] {
        let Some(tok) = tokenizer() else { return };
        let single = tok.encode("Hello", false);
        assert_eq!(single.len(), 1);
        let (g, _wait, _resume) = gate(usize::MAX);
        let kept = g.kept.clone();
        let addr = start_ids(tok, single.repeat(20), true, width, Some(g));
        let barrier = std::sync::Barrier::new(width);
        std::thread::scope(|scope| {
            for i in 0..width {
                let (addr, b) = (&addr, &barrier);
                scope.spawn(move||{
                    b.wait();
                    let resp=request(addr,"POST","/v1/completions",Some(&json!({"prompt":format!("P{i}"),"temperature":0.0,"stream":true,"max_tokens":32,"stop":("ello".to_string()+&"Hello".repeat(9))})));
                    let events=data_events(&resp);
                    assert_eq!(events.iter().filter_map(|v|v["choices"][0]["text"].as_str()).collect::<String>(),"H");
                    assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"],"stop");
                    assert_eq!(resp.matches("[DONE]").count(),1);
                });
            }
        });
        let rows = kept.load(std::sync::atomic::Ordering::SeqCst);
        eprintln!("B{width} match=10 spanning batches={rows}");
        assert_eq!(rows, width);
    }
}

#[test]
fn r3_anthropic_text_only() {
    let Some(tok) = tokenizer() else { return };
    let addr = start(tok, "<think>ello</think>\nHello world", true);
    for stream in [false, true] {
        let resp = request(
            &addr,
            "POST",
            "/v1/messages",
            Some(
                &json!({"model":"test-model","messages":[{"role":"user","content":"P"}],"max_tokens":64,"stream":stream,"thinking":{"type":"enabled"},"stop_sequences":["ello","llo"]}),
            ),
        );
        assert!(!resp.contains("world"), "{resp}");
        let v = if stream {
            data_events(&resp)
                .into_iter()
                .find(|v| v["type"] == "message_delta")
                .unwrap()["delta"]
                .clone()
        } else {
            body_json(&resp)
        };
        assert_eq!(v["stop_reason"], "stop_sequence", "{resp}");
        assert_eq!(v["stop_sequence"], "ello");
    }
}
#[test]
fn r9_first_output_reference() {
    let Some(tok) = tokenizer() else { return };
    let addr = start(tok, "Hello world", false);
    let reply = request(
        &addr,
        "POST",
        "/v1/chat/completions",
        Some(&json!({"messages":[{"role":"user","content":"P"}],"max_tokens":16,"stream":true})),
    );
    assert!(reply.contains("Hello"));
}

#[test]
fn r9_flush_clock_matrix() {
    if !std::path::Path::new(TOK_DIR).exists() {
        eprintln!("missing tokenizer, skip R9");
        return;
    }
    if std::env::var_os("IKARUS_TEST_FLUSH_CHILD").is_some() {
        for width in [1, 8] {
            for (case, script) in [
                ("text", "<think>PrivatePlan</think>\nHello world"),
                (
                    "tool",
                    "<think>PrivatePlan</think>\n<tool_call>\n<function=private_tool>\n<parameter=path>\n/tmp/a\n</parameter>\n</function>\n</tool_call>",
                ),
                ("empty", "<think>PrivatePlan</think>\n"),
            ] {
                let tok = tokenizer().unwrap();
                let ids = tok.encode(script, true);
                let addr = start_ids(tok, ids, false, width, None);
                for path in ["/v1/chat/completions", "/v1/messages", "/v1/completions"] {
                    for stream in [true, false] {
                        eprintln!("CASE {case} {width}");
                        let barrier = std::sync::Barrier::new(width);
                        std::thread::scope(|scope| {
                            for i in 0..width {
                                let (addr, b) = (&addr, &barrier);
                                scope.spawn(move||{
                                    let body=json!({"prompt":format!("P{i}"),"messages":[{"role":"user","content":format!("P{i}")}],"stream":stream,"max_tokens":96,"thinking":{"type":"enabled"},"enable_thinking":true});
                                    b.wait();
                                    let reply=request(addr,"POST",path,Some(&body));
                                    assert!(reply.starts_with("HTTP/1.1 200"),"{reply}");
                                    assert_eq!(reply.contains("Hello"),case=="text");
                                    assert_eq!(reply.contains("private_tool"),case=="tool" && path!="/v1/completions");
                                });
                            }
                        });
                    }
                }
            }
        }
        return;
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "r9_flush_clock_matrix", "--nocapture"])
        .env("IKARUS_TEST_FLUSH_CHILD", "1")
        .env("IKARUS_HTTP_TRACE", "1")
        .output()
        .unwrap();
    let log = String::from_utf8(child.stderr).unwrap();
    assert!(child.status.success(), "{log}");
    assert!(!log.contains("PrivatePlan") && !log.contains("private_tool"));
    let mut count = 0;
    for group in log.split("CASE ").skip(1) {
        let mut lines = group.lines();
        let (case, width) = lines.next().unwrap().split_once(' ').unwrap();
        let rows: Vec<Value> = lines
            .filter_map(|l| l.strip_prefix("IKARUS_HTTP "))
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        let requests: Vec<_> = rows.iter().filter(|r| r["event"] == "request").collect();
        assert_eq!(requests.len(), width.parse::<usize>().unwrap());
        assert_eq!(
            rows.iter().filter(|r| r["event"] == "http_flush").count(),
            requests.len()
        );
        for r in requests {
            let matches: Vec<_> = rows
                .iter()
                .filter(|f| {
                    f["event"] == "http_flush"
                        && f["recv_ns"] == r["recv_ns"]
                        && f["http_request"] == r["http_request"]
                })
                .collect();
            assert_eq!(matches.len(), 1);
            let f = matches[0];
            let chat = r["endpoint"] != "/v1/completions";
            let stream = r["stream"] == true;
            let recv = r["recv_ns"].as_u64().unwrap();
            let first = r["first_token_ns"].as_u64().unwrap();
            assert_eq!(f["role_ns"].is_number(), chat && stream);
            if let Some(role) = f["role_ns"].as_u64() {
                assert!(recv <= role && role <= first);
            }
            assert_eq!(f["reasoning_ns"].is_number(), chat);
            assert_eq!(f["text_ns"].is_number(), case == "text");
            assert_eq!(f["tool_ns"].is_number(), case == "tool" && chat);
            let visible = ["text_ns", "tool_ns"]
                .iter()
                .filter_map(|k| f[*k].as_u64())
                .min();
            assert_eq!(f["visible_ns"].as_u64(), visible);
            assert_eq!(f["visible_ttft_ns"].as_u64(), visible.map(|t| t - recv));
            if let Some(t) = visible {
                assert!(t >= first && t >= f["reasoning_ns"].as_u64().unwrap_or(0));
                if !stream || case == "tool" {
                    assert!(t >= r["terminal_ns"].as_u64().unwrap());
                }
            }
            count += 1;
        }
    }
    assert_eq!(count, 162);
    eprintln!("R9 {count} paired requests and successful flush records");
}

#[test]
fn monitor_loopback_html_and_request_totals() {
    let Some(tok) = tokenizer() else { return };
    let addr = start(tok, "Hallo Welt", false);
    for path in ["/", "/v1", "/v1/", "/monitor", "/index.html"] {
        let response = request(&addr, "GET", path, None);
        assert!(response.contains("Ikarus API Monitor"));
        assert!(!response.contains("Access-Control-Allow-Origin"));
    }
    let reply = body_json(&request(
        &addr,
        "POST",
        "/v1/completions",
        Some(&json!({"prompt":"abc","max_tokens":16})),
    ));
    let snap = body_json(&request(&addr, "GET", "/api/monitor", None));
    let row = &snap["requests"][0];
    assert_eq!(row["status"], "completed");
    assert_eq!(row["output"], "Hallo Welt");
    assert_eq!(
        row["completion_tokens"],
        reply["usage"]["completion_tokens"]
    );
    assert_eq!(row["formatted_prompt"], "abc");
    assert_eq!(snap["total_requests"], 1);
    let metrics = request(&addr, "GET", "/metrics", None);
    assert!(!metrics.contains("Hallo Welt"));
    assert_eq!(body_json(&metrics)["totals"]["requests"], 1);
    let mut tcp = TcpStream::connect(&addr).unwrap();
    tcp.write_all(b"GET /api/monitor HTTP/1.1\r\nHost: other.example\r\n\r\n")
        .unwrap();
    let mut response = String::new();
    tcp.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 403"));
}

#[test]
fn loop_error_never_publishes_a_partial_tool_and_slot_is_reusable() {
    let Some(tok) = tokenizer() else { return };
    let script = "<tool_call>\n<function=calc>\n<parameter=expression>\n1".to_owned()
        + &" + 1".repeat(300);
    let addr = start(tok, &script, true);
    for stream in [false, true] {
        let body = json!({"model":"test-model","messages":[{"role":"user","content":"P"}],
            "max_tokens":1024,"temperature":0.0,"stream":stream});
        let resp = request(&addr, "POST", "/v1/chat/completions", Some(&body));
        assert!(resp.contains("generation_loop"), "{resp}");
        assert!(!resp.contains("\"tool_calls\""));
        assert!(!resp.contains("<tool_call>"));
        if !stream {
            assert!(resp.starts_with("HTTP/1.1 422"), "{resp}");
        }
    }
    let body = json!({"prompt":"P","max_tokens":8,"temperature":0.0});
    let resp = request(&addr, "POST", "/v1/completions", Some(&body));
    assert_eq!(body_json(&resp)["choices"][0]["finish_reason"], "length");
}

// Errors must arrive as HTTP 400 even when the client asked for SSE.
#[test]
fn reject_dropped_prompts_bad_limits_and_unavailable_scores() {
    let Some(tok) = tokenizer() else { return };
    let addr = start(tok, "Hallo Welt", false);
    let check = |path: &str, body: Value, field: &str| {
        let r = request(&addr, "POST", path, Some(&body));
        assert!(r.starts_with("HTTP/1.1 400"), "{path} {body} => {r}");
        let error = body_json(&r);
        assert!(error["error"]["message"].as_str().unwrap().contains(field), "{error}");
    };
    for stream in [true, false] {
        for prompt in [json!(["Hi", "Bye"]), json!([]), json!([1])] {
            check("/v1/completions", json!({"prompt":prompt,"stream":stream}), "prompt");
        }
        for path in ["/v1/completions", "/v1/chat/completions", "/v1/messages"] {
            let mut input = if path == "/v1/completions" {
                json!({"prompt":"Hi"})
            } else {
                json!({"messages":[{"role":"user","content":"Hi"}]})
            };
            input["stream"] = json!(stream);
            for (field, bad) in [
                ("max_tokens", json!(-1)),
                ("max_tokens", json!(0)),
                ("max_tokens", json!(1.5)),
                ("max_tokens", json!("2")),
                ("max_tokens", json!(false)),
                ("max_completion_tokens", json!(-1)),
                ("logprobs", json!(true)),
                ("logprobs", json!(0)),
                ("logprobs", json!(3)),
                ("top_logprobs", json!(2)),
            ] {
                let mut body = input.clone();
                body[field] = bad;
                check(path, body, field);
            }
            input["max_completion_tokens"] = json!(1);
            if path == "/v1/messages" {
                check(path, input, "max_completion_tokens");
            } else {
                input["max_tokens"] = json!(-1);
                check(path, input, "max_tokens");
            }
        }
    }
}

// An incoming alias must not relabel the active backend, even in the first SSE event.
#[test]
fn model_identity_single_prompt_and_limit_precedence() {
    let Some(tok) = tokenizer() else { return };
    let addr = start(tok, "Hallo Welt", false);
    let models = body_json(&request(&addr, "GET", "/v1/models", None));
    assert_eq!(models["data"][0]["id"], "test-model");
    for path in ["/v1/completions", "/v1/chat/completions", "/v1/messages"] {
        for stream in [false, true] {
            let mut body = if path == "/v1/completions" {
                json!({"prompt":["Hi"]})
            } else {
                json!({"messages":[{"role":"user","content":"Hi"}]})
            };
            body["model"] = json!("other");
            body["stream"] = json!(stream);
            body["logprobs"] = json!(false);
            body["top_logprobs"] = json!(0);
            body["max_tokens"] = json!(2);
            if path != "/v1/messages" {
                body["max_completion_tokens"] = json!(1);
            }
            let r = request(&addr, "POST", path, Some(&body));
            assert!(r.starts_with("HTTP/1.1 200"), "{r}");
            let v = if stream { data_events(&r).remove(0) } else { body_json(&r) };
            let message = v.get("message").unwrap_or(&v);
            assert_eq!(message["model"], models["data"][0]["id"], "{r}");
            if !stream && path != "/v1/messages" {
                assert_eq!(v["usage"]["completion_tokens"], 1);
                assert_eq!(v["choices"][0]["finish_reason"], "length");
            }
        }
    }
    let body = json!({"prompt":"Hi","max_tokens":null,"logprobs":null});
    let r = request(&addr, "POST", "/v1/completions", Some(&body));
    assert_eq!(body_json(&r)["choices"][0]["text"], "Hallo Welt");
}
