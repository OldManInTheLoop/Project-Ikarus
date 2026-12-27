//! CPU-Diagnose: startet den echten HTTP/Anthropic/OpenAI-Server mit einem
//! deterministischen Fake-Graph, der einen festen Text ausgibt. Damit lässt
//! sich die Claude-Code-CLI ohne B70/GPU gegen das Protokoll testen.
//! Aufruf: mock_server <tokenizer-dir> <addr> <antworttext>

use ikarus_adapter::{Adapter, Graph, Row};
use ikarus_server::api::ServerConfig;
use ikarus_server::backend::spawn_backend;
use ikarus_server::http::start_server;
use ikarus_server::tokenizer::QwenTokenizer;
use std::net::TcpListener;
use std::sync::Arc;

struct FakeGraph {
    slots: usize,
    chunk: usize,
    context: usize,
    script: Vec<u32>,
    states: Vec<Vec<u32>>,
    produced: Vec<usize>,
    logit_len: usize,
}

impl Graph for FakeGraph {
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
            return Err("fake graph state mismatch".into());
        }
        self.states[slot].extend_from_slice(ids);
        if !last {
            return Ok(None);
        }
        let idx = self.produced[slot];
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

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        eprintln!("Usage: mock_server <tokenizer-dir> <addr> <antworttext>");
        std::process::exit(2);
    }
    let tok = Arc::new(QwenTokenizer::from_dir(std::path::Path::new(&a[0])).expect("Tokenizer"));
    let addr = &a[1];
    let script_text = &a[2];
    let mut script = tok.encode(script_text, true);
    script.push(tok.eos_token_id());
    let logit_len = script.iter().copied().max().unwrap_or(0) as usize + 1;
    let backend = spawn_backend(1, 65536, 64, "mock".into(), move || {
        let graph = FakeGraph {
            slots: 1,
            chunk: 64,
            context: 65536,
            script,
            states: vec![Vec::new()],
            produced: vec![0],
            logit_len,
        };
        let adapter = Adapter::new(graph)
            .map_err(|e| e.to_string())?
            .with_batching(true);
        Ok(adapter)
    })
    .expect("backend");
    let cfg = ServerConfig {
        model: "qwen4-35b-a3b".into(),
        api_key: None,
        context_limit: 65536,
        default_max_tokens: 512, vision: None
    };
    let listener = TcpListener::bind(addr).expect("bind");
    let (bound, _h) = start_server(listener, backend, tok, cfg).expect("server");
    println!("mock ikarus-server on http://{bound}");
    loop {
        std::thread::sleep(std::time::Duration::from_secs(3600));
    }
}
