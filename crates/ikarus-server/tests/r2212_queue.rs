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
fn eight_long_prompts_are_all_accepted() {
    let (b, _) = backend((8, 65536, 4096), 2, usize::MAX);
    let rx: Vec<_> = (0..8u32)
        .map(|c| b.submit(NewRequest::new(c.into(), vec![c + 1; 40_000], 2)).unwrap())
        .collect();
    let mut failed = vec![];
    for (i, rx) in rx.iter().enumerate() {
        loop {
            match rx.recv_timeout(Duration::from_secs(60)).unwrap() {
                BackendEvent::Finished { .. } => break,
                BackendEvent::Failed { message, .. } => {
                    failed.push((i, message));
                    break;
                }
                _ => {}
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// More than the queue holds: a retryable 503, never a 500.
#[test]
fn overflow_is_reported_as_busy() {
    let (b, _) = backend((1, 512, 64), 20, usize::MAX);
    let rx: Vec<_> = (0..100u32)
        .map(|c| b.submit(NewRequest::new(c.into(), vec![1; 8], 2)).unwrap())
        .collect();
    let busy = rx
        .iter()
        .filter(|rx| loop {
            match rx.recv_timeout(Duration::from_secs(30)).unwrap() {
                BackendEvent::Busy { .. } => break true,
                BackendEvent::Failed { message } => panic!("{message}"),
                BackendEvent::Finished { .. } => break false,
                _ => {}
            }
        })
        .count();
    assert!((1..=35).contains(&busy), "{busy}");
}
