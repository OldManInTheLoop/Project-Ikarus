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

/// An orphaned socket answers probes for net.ipv4.tcp_fin_timeout (60 s).
/// A client that closes (time-out, Ctrl-C) sends FIN, not RST. A JSON request must not
/// keep its slot for the rest of the answer, a half-closed client still gets its answer.
#[test]
#[ignore = "90 s"]
fn closed_json_client_releases_the_slot_but_half_close_is_served() {
    let (b, steps) = backend((1, 4096, 64), 50, usize::MAX);
    let Some(addr) = serve(b) else { return };
    let half = |n: usize| {
        let s = open(&addr, "POST", "/v1/completions", &json!({"prompt":"x","max_tokens":n}).to_string());
        s.shutdown(std::net::Shutdown::Write).unwrap();
        s
    };
    let mut s = half(260); // 13 s, longer than the detection
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    assert!(out.starts_with("HTTP/1.1 200"), "{out}");
    let before = steps.load(Ordering::SeqCst);
    assert!(before >= 260);
    let s = open(&addr, "POST", "/v1/completions", &json!({"prompt":"x","max_tokens":3000}).to_string());
    std::thread::sleep(Duration::from_millis(500));
    drop(s);
    std::thread::sleep(Duration::from_secs(75));
    let a = steps.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_secs(1));
    let z = steps.load(Ordering::SeqCst);
    eprintln!("steps after close {}", z - before);
    assert_eq!(a, z, "still generating 76 s after the client left");
}
