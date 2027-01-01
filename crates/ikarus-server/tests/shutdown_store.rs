//! An open connection must not cut off the conversations on their way to disk (review 25.12.2026).
use ikarus_adapter::{Adapter, DiskOptions, Graph, Row};
use ikarus_scheduler::NewRequest;
use ikarus_server::api::ServerConfig;
use ikarus_server::backend::{BackendEvent, spawn_backend};
use ikarus_server::tokenizer::QwenTokenizer;
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
use std::time::Duration;

const TOK_DIR: &str = "/path/to/model";

struct Slow;
impl Graph for Slow {
    type Snapshot = usize;
    fn shape(&self) -> (usize, usize, usize) { (1, 16384, 4096) }
    fn step(&mut self, _: usize, _: usize, _: &[u32], last: bool) -> Result<Option<Row>, String> {
        let mut logits = vec![0.; 100];
        logits[64] = 9.;
        Ok(last.then(|| Row { logits, hidden: vec![0.] }))
    }
    fn intact(&self) -> bool { true }
    fn park_bytes(&self, pos: usize) -> Option<usize> { Some(pos) }
    fn layout(&self) -> Option<String> { Some("slow".into()) }
    /// Longer than the 5 s that open connections get.
    fn save(&mut self, _: usize, pos: usize, _: usize) -> Result<(usize, usize), String> { std::thread::sleep(Duration::from_secs(7)); Ok((pos, pos)) }
    fn export<'a>(&self, m: &'a usize) -> Option<(Vec<u8>, std::borrow::Cow<'a, [u8]>)> { Some((vec![1], vec![7u8; *m].into())) }
}

#[test]
fn an_open_connection_does_not_cut_off_storing() {
    let Ok(tok) = QwenTokenizer::from_dir(std::path::Path::new(TOK_DIR)) else { eprintln!("skipped: no tokenizer"); return };
    let dir = std::env::temp_dir().join(format!("ikarus-shutdown-{}", std::process::id()));
    let d = dir.clone();
    let b = spawn_backend(1, 16384, 4096, "fake".into(), move || {
        Adapter::new(Slow).map_err(String::from)?.with_batching(true).with_rest(None)
            .with_disk(DiskOptions { dir: d, limit: 1 << 30, age: Duration::from_secs(3600), after: None, min_tokens: 4096, tag: "t".into() })
    }).unwrap();
    let rx = b.submit(NewRequest::new(1, vec![5; 5000], 2)).unwrap();
    while !matches!(rx.recv().unwrap(), BackendEvent::Finished { .. }) {}
    let cfg = ServerConfig { model: "fake".into(), api_key: None, context_limit: 16384, default_max_tokens: 64, vision: None };
    let stop = Arc::new(AtomicBool::new(false));
    let (addr, http) = ikarus_server::http::start_server_with_shutdown(TcpListener::bind("127.0.0.1:0").unwrap(), b, Arc::new(tok), cfg, stop.clone()).unwrap();
    let open = TcpStream::connect(addr).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    stop.store(true, Ordering::SeqCst);
    http.join().unwrap();
    // main exits here.
    let files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).collect();
    let _ = std::fs::remove_dir_all(&dir);
    drop(open);
    assert!(files.len() == 1 && files[0].extension().is_some_and(|e| e == "kv"), "{files:?}");
}
