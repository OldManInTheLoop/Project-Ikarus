//! Loopback monitor, always on. No disk history or HTTP headers.
use ikarus_adapter::{GraphStats, KvView, Place};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    sync::Mutex,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
const LIMIT: usize = 32768;
pub(crate) fn clip(s: &str) -> &str {
    &s[..s.floor_char_boundary(LIMIT.min(s.len()))]
}
fn unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
fn rate(n: usize, ms: f64) -> f64 {
    if ms > 0.05 { 1000. * n as f64 / ms } else { 0. }
}
#[derive(Default)]
struct Stats {
    rows: VecDeque<Value>,
    requests: usize,
    prompt: usize,
    cached: usize,
    output: usize,
    p: usize,
    d: usize,
    pm: f64,
    dm: f64,
    offered: usize,
    accepted: usize,
    last_p: f64,
    last_d: f64,
    /// Kumulierte aktive GPU-Energie (nur während Scheduler-Schritten, ohne Leerlauf) in µJ.
    active_energy_uj: u64,
    prefill_energy_uj: u64,
    decode_energy_uj: u64,
    /// Live-Stand der Experten im VRAM und CPU-Worker vom Graph.
    graph: GraphStats,
    /// Wo die Gespräche liegen.
    kv: KvView,
}
pub struct Monitor {
    mode: String,
    start: Instant,
    since: u64,
    stats: Mutex<Stats>,
    /// Zustandsbehafteter Hardware-Sampler (GPU-Stats, SysRAM, CPU-Last, Energiezähler).
    hw: Mutex<crate::hw::HwSampler>,
}
impl Monitor {
    /// Erzeugt den Monitor mit optionaler PCI-Device-ID der Zielkarte und initialen Graph-Stats.
    pub fn with_device(mode: String, pci_device_id: Option<u32>, initial_graph: GraphStats, initial_kv: KvView) -> Self {
        let mut s = Stats::default();
        (s.graph, s.kv) = (initial_graph, initial_kv);
        Self {
            mode,
            start: Instant::now(),
            since: unix(),
            stats: Mutex::new(s),
            hw: Mutex::new(crate::hw::HwSampler::new(pci_device_id)),
        }
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, Stats> {
        self.stats.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Schneller Einzellesevorgang des Karten-Energiezählers (µJ) für die Schrittmessung.
    pub fn energy_uj(&self) -> Option<u64> {
        self.hw.lock().unwrap_or_else(|e| e.into_inner()).energy_uj()
    }
    /// Aktualisiert die Live-Zahlen zu Experten im VRAM und CPU-Workern.
    pub fn set_graph_stats(&self, g: GraphStats, kv: KvView) {
        let mut s = self.lock();
        (s.graph, s.kv) = (g, kv);
    }
    pub fn step(&self, p: usize, d: usize, rows: usize, items: usize, ns: u64, energy_uj: u64) {
        let mut s = self.lock();
        let ms = ns as f64 / 1e6;
        // Ein Schritt ist entweder Prefill oder Decode; Energie anteilig je Phase zählen.
        s.active_energy_uj = s.active_energy_uj.saturating_add(energy_uj);
        if p > 0 {
            s.p += p;
            s.pm += ms;
            s.prefill_energy_uj = s.prefill_energy_uj.saturating_add(energy_uj);
        } else {
            s.d += d;
            s.dm += ms;
            s.decode_energy_uj = s.decode_energy_uj.saturating_add(energy_uj);
        }
        if rows > 0 {
            s.offered += rows.saturating_sub(items);
            s.accepted += d.saturating_sub(items);
        }
    }
    pub fn begin(&self, id: u64, ep: &str, model: &str, body: &[u8]) {
        let row = json!({"id":id,"endpoint":ep,"started_unix":unix(),"model":model,"status":"generating","raw_request":clip(std::str::from_utf8(body).unwrap_or_default()),"formatted_prompt":"","output":"","tool_calls_json":"","error":"","finish_reason":"","prompt_tokens":0,"cached_tokens":0,"completion_tokens":0,"prompt_ms":0,"predicted_ms":0,"prompt_tps":0,"decode_tps":0});
        let mut s = self.lock();
        s.requests += 1;
        if s.rows.len() >= 100 {
            if let Some(i) = s.rows.iter().rposition(|r| r["status"] != "generating") {
                s.rows.remove(i);
            } else {
                return;
            }
        }
        s.rows.push_front(row);
    }
    pub fn update(&self, id: u64, f: impl FnOnce(&mut Value)) {
        if let Some(r) = self.lock().rows.iter_mut().find(|r| r["id"] == id) {
            f(r)
        }
    }
    pub fn done(&self, id: u64, g: &crate::api::Generation, ms: f64, decode: f64) {
        let (p, c, n) = (
            g.prompt_tokens,
            g.usage.cached_prompt_tokens,
            g.usage.generated_tokens,
        );
        let pr = rate(p.saturating_sub(c), ms);
        let dr = rate(n.saturating_sub(1), decode);
        let calls = if g.parsed.has_tool_calls() {
            json!(crate::http::openai_tool_calls(g)).to_string()
        } else {
            String::new()
        };
        let mut s = self.lock();
        s.prompt += p;
        s.cached += c;
        s.output += n;
        s.last_p = pr;
        s.last_d = dr;
        if let Some(r) = s.rows.iter_mut().find(|r| r["id"] == id) {
            r["status"] = json!("completed");
            r["output"] = json!(clip(&g.parsed.content));
            r["completion_tokens"] = json!(n);
            r["cached_tokens"] = json!(c);
            r["prompt_ms"] = json!(ms);
            r["predicted_ms"] = json!(decode);
            r["prompt_tps"] = json!(pr);
            r["decode_tps"] = json!(dr);
            r["tool_calls_json"] = json!(clip(&calls));
            r["finish_reason"] = json!(crate::http::openai_finish_reason(g));
        }
    }
    pub fn snapshot(&self, b: &crate::backend::BackendHandle, metrics: bool) -> String {
        // Hardware-Abfrage außerhalb des Stats-Locks, damit laufende Schritte nicht blockieren.
        let hardware = self.hw.lock().unwrap_or_else(|e| e.into_inner()).sample();
        let s = self.lock();
        let active = s
            .rows
            .iter()
            .filter(|r| r["status"] == "generating")
            .count();
        let status = if !b.is_alive() {
            "faulted"
        } else if active == 0 {
            "ready"
        } else {
            "busy"
        };
        // Aktive Energie je Ausgabetoken (kJ/tok und J/tok) ohne Leerlaufanteil.
        let out_tok = s.output.max(s.d);
        let active_kj = s.active_energy_uj as f64 / 1e9;
        let prefill_kj = s.prefill_energy_uj as f64 / 1e9;
        let decode_kj = s.decode_energy_uj as f64 / 1e9;
        let kj_per_token = if out_tok > 0 && s.active_energy_uj > 0 {
            Some(active_kj / out_tok as f64)
        } else {
            None
        };
        let j_per_token = kj_per_token.map(|v| v * 1000.0);
        let decode_kj_per_token = if s.d > 0 && s.decode_energy_uj > 0 {
            Some(decode_kj / s.d as f64)
        } else {
            None
        };
        let decode_j_per_token = decode_kj_per_token.map(|v| v * 1000.0);
        let energy = json!({
            "active_kj": active_kj,
            "prefill_kj": prefill_kj,
            "decode_kj": decode_kj,
            "kj_per_token": kj_per_token,
            "j_per_token": j_per_token,
            "decode_kj_per_token": decode_kj_per_token,
            "decode_j_per_token": decode_j_per_token,
        });
        let g = s.graph;
        let hit_pct = if !g.experts_offloaded && g.experts_total > 0 {
            Some(100.0)
        } else if g.pool_used > 0 {
            Some(100.0 * g.pool_used.saturating_sub(g.pool_missed) as f64 / g.pool_used as f64)
        } else {
            None
        };
        let experts = json!({
            "in_vram": g.experts_in_vram,
            "total": g.experts_total,
            "layers": g.expert_layers,
            // Ganzes Modell; `in_vram` und `total` gelten je Schicht.
            "loaded_all": g.experts_loaded,
            "total_all": g.experts_all,
            "pool_bytes": g.expert_pool_bytes,
            "offloaded": g.experts_offloaded,
            "used": g.pool_used,
            "missed": g.pool_missed,
            "on_cpu": g.pool_cpu,
            "copied_bytes": g.pool_copied_bytes,
            "hit_pct": hit_pct,
        });
        let talks: Vec<_> = s.kv.talks.iter().map(|t| json!({
            "place": match t.place { Place::Vram => "vram", Place::Ram => "ram", Place::Ssd => "ssd" },
            "slot": t.slot, "active": t.active, "tokens": t.tokens, "bytes": t.bytes,
        })).collect();
        let kv = json!({"vram_bytes": s.kv.vram, "ram_bytes": s.kv.ram, "ssd_bytes": s.kv.ssd, "shared_heads": s.kv.heads, "conversations": talks});
        let ple = g.ple.map(|[calls, rows, bytes, ns]| json!({"source":"ssd","reads":calls,"rows":rows,"bytes":bytes,"ms":ns as f64 / 1e6}));
        let cpu_workers = json!({
            "experts": g.cpu_workers,
            "host_threads": hardware["cpu"]["host_threads"],
            "process_threads": hardware["cpu"]["process_threads"],
            "util_pct": hardware["cpu"]["util_pct"],
        });
        let totals = json!({"since":self.since,"requests":s.requests,"prompt_tokens":s.prompt,"reused":s.cached,"output_tokens":s.output,"decode_ms":s.dm,"prompt_ms":s.pm,"drafts_accepted":s.accepted,"drafts_offered":s.offered,"energy_kj":active_kj,"kj_per_token":kj_per_token});
        let default_lang = crate::i18n::default_lang().code();
        let data = if metrics {
            let rows:Vec<_>=s.rows.iter().rev().map(|r| json!({"prompt_total":r["prompt_tokens"],"decode_tok_s":r["decode_tps"],"prompt_ms":r["prompt_ms"],"status":r["status"]})).collect();
            json!({"model":b.model(),"default_lang":default_lang,"engine":{"name":"ikarus","slots":b.slots()},"totals":totals,"hardware":hardware,"experts":experts,"cpu_workers":cpu_workers,"kv":kv,"ple":ple,"energy":energy,"requests":rows})
        } else {
            json!({"engine":"ikarus","model":b.model(),"mode":self.mode,"default_lang":default_lang,"totals":totals,"hardware":hardware,"experts":experts,"cpu_workers":cpu_workers,"kv":kv,"ple":ple,"energy":energy,"status":status,"active_slots":active,"max_batch":b.slots(),"max_ctx":b.context(),"uptime_s":self.start.elapsed().as_secs(),"total_requests":s.requests,"total_prompt_tokens":s.prompt,"total_cached_tokens":s.cached,"total_completion_tokens":s.output,"cache_hit_pct":100.*s.cached as f64/s.prompt.max(1) as f64,"last_prompt_tps":s.last_p,"last_decode_tps":s.last_d,"prefill_tps":rate(s.p,s.pm),"decode_tps":rate(s.d,s.dm),"requests":s.rows})
        };
        drop(s);
        data.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ikarus_adapter::{Adapter, Graph, Row};

    struct DummyGraph(GraphStats);
    impl Graph for DummyGraph {
        type Snapshot = ();
        fn kv_vram(&self) -> usize { 77 }
        fn stats(&self) -> GraphStats {
            self.0
        }
        fn shape(&self) -> (usize, usize, usize) {
            (2, 4096, 64)
        }
        fn step(&mut self, _: usize, _: usize, _: &[u32], _: bool) -> Result<Option<Row>, String> {
            Ok(None)
        }
    }

    #[test]
    fn energy_and_expert_stats_in_monitor_and_metrics() {
        // Prüft kJ/Token, Experten im VRAM (Pool + Hit-Rate), CPU-Worker und SysRAM im Snapshot.
        let gs = GraphStats {
            experts_in_vram: 192,
            experts_total: 512,
            expert_layers: 48,
            expert_pool_bytes: 12 * (1 << 30),
            experts_offloaded: true,
            pool_used: 1000,
            pool_missed: 120,
            pool_copied_bytes: 2 * (1 << 30),
            pool_cpu: 0,
            cpu_workers: 8,
            experts_loaded: 9000,
            experts_all: 24576,
            ple: Some([3, 48, 196_608, 2_500_000]),
        };
        let b = crate::backend::spawn_backend(2, 4096, 64, "test-model".into(), move || {
            Adapter::new(DummyGraph(gs)).map_err(String::from)
        })
        .unwrap();
        b.enable_monitor_with_device("MTP · K=3".into(), None);
        let m = b.monitor.get().unwrap();
        // 1000 Prompt-Token (10 ms, 2.0 J) + 50 Decode-Token (250 ms, 48.0 J) => 50 J = 0.05 kJ gesamt.
        m.step(1000, 0, 0, 1, 10_000_000, 2_000_000);
        m.step(0, 50, 60, 10, 250_000_000, 48_000_000);

        for is_metrics in [false, true] {
            let v: Value = serde_json::from_str(&m.snapshot(&b, is_metrics)).unwrap();
            assert!(matches!(v["default_lang"].as_str(), Some("de" | "en" | "it" | "fr")));
            assert_eq!(v["experts"]["in_vram"], 192);
            assert_eq!(v["experts"]["total"], 512);
            assert_eq!(v["experts"]["layers"], 48);
            assert_eq!(v["experts"]["offloaded"], true);
            assert!((v["experts"]["hit_pct"].as_f64().unwrap() - 88.0).abs() < 1e-6);
            assert_eq!(v["cpu_workers"]["experts"], 8);
            assert_eq!((&v["experts"]["loaded_all"], &v["experts"]["total_all"]), (&json!(9000), &json!(24576)));
            assert_eq!(v["kv"], json!({"vram_bytes":77,"ram_bytes":0,"ssd_bytes":0,"shared_heads":0,"conversations":[]}));
            assert_eq!(v["ple"], json!({"source":"ssd","reads":3,"rows":48,"bytes":196_608,"ms":2.5}));
            assert!(v["hardware"]["sys_ram"]["total_bytes"].as_u64().unwrap() > 0);
            assert!(v["hardware"]["sys_ram"]["used_bytes"].as_u64().unwrap() > 0);
            assert!((v["energy"]["active_kj"].as_f64().unwrap() - 0.05).abs() < 1e-9);
            assert!((v["energy"]["kj_per_token"].as_f64().unwrap() - 0.001).abs() < 1e-9);
            assert!((v["energy"]["j_per_token"].as_f64().unwrap() - 1.0).abs() < 1e-6);
            assert!((v["energy"]["decode_j_per_token"].as_f64().unwrap() - 0.96).abs() < 1e-6);
        }
    }

    #[test]
    fn monitor_html_contains_all_four_languages() {
        let html = include_str!("monitor.html");
        assert!(html.contains("<title>Ikarus API Monitor</title>"));
        assert!(html.contains("id=\"langSel\""));
        for code in ["de:{", "en:{", "it:{", "fr:{"] {
            assert!(html.contains(code), "missing {code} dictionary in monitor.html");
        }
    }
}
