//! CPU regression, fake graph over real TCP (review 22.12.2026).
#![allow(dead_code, unused_imports)]
use ikarus_adapter::{Adapter, Graph, Row};
use ikarus_scheduler::NewRequest;
use ikarus_server::api::ServerConfig;
use ikarus_server::backend::{BackendEvent, BackendHandle, spawn_backend};
use ikarus_server::http::start_server;
use ikarus_server::tokenizer::QwenTokenizer;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const TOK_DIR: &str =
    "/path/to/qwen4-tokenizer";

/// Endless "a" tokens; optional pause per step and optional failure at a step.
struct Fake {
    shape: (usize, usize, usize),
    pause: Duration,
    steps: Arc<AtomicUsize>,
    fail_at: usize,
    token: u32,
}
impl Graph for Fake {
    type Snapshot = ();
    fn shape(&self) -> (usize, usize, usize) {
        self.shape
    }
    fn step(&mut self, _: usize, _: usize, _: &[u32], last: bool) -> Result<Option<Row>, String> {
        std::thread::sleep(self.pause);
        let n = self.steps.fetch_add(1, Ordering::SeqCst) + 1;
        if n >= self.fail_at {
            return Err("device lost".into());
        }
        // Alternate so the loop guard stays quiet for short answers.
        let mut logits = vec![0.; self.token as usize + 2];
        logits[self.token as usize + n % 2] = 9.;
        Ok(last.then(|| Row { logits, hidden: vec![0.] }))
    }
}

fn backend(shape: (usize, usize, usize), pause: u64, fail_at: usize) -> (BackendHandle, Arc<AtomicUsize>) {
    let steps = Arc::new(AtomicUsize::new(0));
    let count = steps.clone();
    let b = spawn_backend(shape.0, shape.1, shape.2, "fake".into(), move || {
        Adapter::new(Fake { shape, pause: Duration::from_millis(pause), steps: count, fail_at, token: 64 })
            .map_err(String::from)
    })
    .unwrap();
    (b, steps)
}

fn serve(b: BackendHandle) -> Option<String> {
    let tok = QwenTokenizer::from_dir(std::path::Path::new(TOK_DIR)).ok()?;
    let cfg = ServerConfig {
        model: "fake".into(),
        api_key: None,
        context_limit: b.context(),
        default_max_tokens: 64, vision: None
    };
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    Some(start_server(l, b, Arc::new(tok), cfg).unwrap().0.to_string())
}

fn open(addr: &str, method: &str, path: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(s, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    s
}
fn call(addr: &str, method: &str, path: &str, body: &Value) -> (String, Value) {
    let mut s = open(addr, method, path, &if body.is_null() { String::new() } else { body.to_string() });
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let (h, b) = out.split_once("\r\n\r\n").unwrap();
    (h.lines().next().unwrap().into(), serde_json::from_str(b).unwrap_or(Value::Null))
}

#[test]
fn context_error_is_recognised_by_agents() {
    let (b, _) = backend((1, 512, 64), 0, usize::MAX);
    let Some(addr) = serve(b) else { return };
    let long = json!({"messages":[{"role":"user","content":"x ".repeat(800)}],"max_tokens":4});
    let (s, v) = call(&addr, "POST", "/v1/chat/completions", &long);
    assert!(s.contains("400"));
    assert_eq!(v["error"]["code"], "context_length_exceeded");
    assert!(v["error"]["message"].as_str().unwrap().contains("maximum context length is 512 tokens"));
    let (s, v) = call(&addr, "POST", "/v1/messages", &long);
    assert!(s.contains("400"));
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert!(v["error"]["message"].as_str().unwrap().starts_with("prompt is too long: "), "{v}");
}

/// Anthropic counts cached tokens outside input_tokens.
#[test]
fn anthropic_usage_counts_each_prompt_token_once() {
    let (b, _) = backend((1, 1024, 64), 0, usize::MAX);
    let Some(addr) = serve(b) else { return };
    let mut body = json!({"messages":[{"role":"user","content":"x ".repeat(300)}],"max_tokens":1});
    let count = |body: &Value| {
        call(&addr, "POST", "/v1/messages/count_tokens", body).1["input_tokens"].as_u64().unwrap()
    };
    let turn = |body: &mut Value| {
        let m = body["messages"].as_array_mut().unwrap();
        m.push(json!({"role":"assistant","content":"ok"}));
        m.push(json!({"role":"user","content":"more"}));
        count(body)
    };
    call(&addr, "POST", "/v1/messages", &body);
    let n = turn(&mut body);
    let u = call(&addr, "POST", "/v1/messages", &body).1["usage"].clone();
    let cached = u["cache_read_input_tokens"].as_u64().unwrap();
    assert!(cached > 300);
    assert_eq!(u["input_tokens"].as_u64().unwrap() + cached, n, "{u}");
    let n = turn(&mut body);
    body["stream"] = json!(true);
    let mut out = String::new();
    open(&addr, "POST", "/v1/messages", &body.to_string()).read_to_string(&mut out).unwrap();
    let last = out.lines().rfind(|l| l.contains("\"message_delta\"") && l.starts_with("data")).unwrap();
    let u = serde_json::from_str::<Value>(&last[6..]).unwrap()["usage"].clone();
    assert_eq!(u["input_tokens"].as_u64().unwrap() + u["cache_read_input_tokens"].as_u64().unwrap(), n, "{u}");
}

/// `/health` reports a hanging step from this age on, so it must follow the step.
#[test]
fn step_age_follows_the_running_step() {
    let (b, _) = backend((1, 512, 64), 400, usize::MAX);
    // The worker announces readiness before its first watched rest_idle.
    // Finishing a request can also overlap that maintenance window.
    let expect_idle = || {
        let start = Instant::now();
        while !b.step_age().is_zero() {
            assert!(start.elapsed() < Duration::from_secs(1), "worker did not become idle");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    expect_idle();
    let rx = b.submit(NewRequest::new(1, vec![5; 8], 1)).unwrap();
    std::thread::sleep(Duration::from_millis(250));
    let age = b.step_age();
    assert!(age >= Duration::from_millis(100) && age < Duration::from_secs(5), "{age:?}");
    while !matches!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), BackendEvent::Finished { .. }) {}
    expect_idle();
}
