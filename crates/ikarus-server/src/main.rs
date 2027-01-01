//! Ikarus Neubau: OpenAI- und Anthropic-kompatibler HTTP/SSE-Server.
//!
//! Lädt das Qwen4-Modell (Option B), startet den Worker mit `Resident` und
//! bietet gleichzeitig OpenAI (`/v1/chat/completions`, `/v1/completions`) und
//! Anthropic Messages (`/v1/messages`) an. Letzteres ist das Protokoll, das
//! Claude Code über `ANTHROPIC_BASE_URL` spricht.

mod memory;

use ikarus_adapter::{Adapter, DraftSource, Graph, device::Resident};
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::model::{LoadOptions, Model};
use ikarus_server::api::ServerConfig;
use ikarus_engine::engine::nano::Nano;
use ikarus_loader::nano::NanoModel;
use ikarus_server::backend::spawn_backend;
use ikarus_server::http::start_server_with_shutdown;
use ikarus_server::i18n::{self, Lang};
use ikarus_server::tokenizer::QwenTokenizer;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;

const TURN_MARK_MIN: usize = 256;

struct Args {
    lang: Lang,
    turn_marks: bool,
    verify: Option<(DraftSource, usize)>,
    bind: String,
    gguf: PathBuf,
    tokenizer: Option<PathBuf>,
    langfix: Option<PathBuf>,
    mtp_head: Option<PathBuf>,
    mmproj: Option<PathBuf>,
    image_max_tokens: usize,
    slots: usize,
    context: usize,
    chunk: usize,
    mode: String,
    model: String,
    api_key: Option<String>,
    max_tokens: usize,
}

fn parse_args() -> Result<Args, String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    // Sprache vorab aus `--lang` oder Umgebung ermitteln, damit bereits `--help` und Parse-Fehler lokalisiert sind.
    let mut lang = Lang::from_env();
    for w in a.windows(2) {
        if w[0] == "--lang"
            && let Some(parsed) = Lang::parse(&w[1])
        {
            lang = parsed;
        }
    }
    if a.is_empty() || a.iter().any(|x| x == "--help" || x == "-h") {
        return Err(i18n::usage(lang).to_string());
    }
    let mut verify = None;
    let mut depth = None;
    let mut mtp_head = None;
    let mut mmproj = None;
    let mut image_max_tokens = 4096usize;
    let mut turn_marks = true;
    let mut bind = "127.0.0.1:8025".to_string();
    let mut gguf: Option<PathBuf> = None;
    let mut tokenizer = None;
    let mut langfix = None;
    let mut slots = 2usize;
    let mut context = 65536usize;
    let mut chunk = 1024usize;
    let mut mode = "fast".to_string();
    let mut model = "qwen4-35b-a3b".to_string();
    let mut api_key = None;
    let mut max_tokens = 2048usize;
    let mut i = 0usize;
    while i < a.len() {
        let arg = &a[i];
        let mut next = |what: &str| -> Result<String, String> {
            i += 1;
            a.get(i)
                .cloned()
                .ok_or_else(|| i18n::cli::missing_arg(lang, what))
        };
        match arg.as_str() {
            "--lang" => {
                let raw = next(arg)?;
                lang = Lang::parse(&raw).ok_or_else(|| i18n::cli::invalid_lang(lang))?;
            }
            "--verify" => {
                verify = Some(match next(arg)?.as_str() {
                    "lookup" => DraftSource::Lookup,
                    "mtp" => DraftSource::Mtp,
                    _ => return Err(i18n::cli::invalid_verify(lang).into()),
                })
            }
            "--turn-marks" => turn_marks = true,
            "--no-turn-marks" => turn_marks = false,
            "--drafts" => {
                depth = Some(
                    next(arg)?
                        .parse::<usize>()
                        .map_err(|_| i18n::cli::invalid_drafts(lang))?,
                )
            }
            "--serve" | "--listen" | "--bind" => bind = next(arg)?,
            "--gguf" | "--model-path" => gguf = Some(PathBuf::from(next(arg)?)),
            "--tokenizer" => tokenizer = Some(PathBuf::from(next(arg)?)),
            // Flash-Next: folder with the MTP head, which its GGUF does not hold. Turns drafting on.
            "--mtp-head" => mtp_head = Some(PathBuf::from(next(arg)?)),
            // Vision encoder of the model. Its weights stay in RAM, the card holds it only while it reads a picture.
            "--mmproj" => mmproj = Some(PathBuf::from(next(arg)?)),
            "--image-max-tokens" => {
                image_max_tokens = next(arg)?
                    .parse()
                    .map_err(|_| i18n::cli::invalid_value(lang, "--image-max-tokens"))?
            }
            "--langfix" => langfix = Some(PathBuf::from(next(arg)?)),
            "--slots" => {
                slots = next(arg)?
                    .parse()
                    .map_err(|_| i18n::cli::invalid_value(lang, "--slots"))?
            }
            "--context" => {
                context = next(arg)?
                    .parse()
                    .map_err(|_| i18n::cli::invalid_value(lang, "--context"))?
            }
            "--chunk" => {
                chunk = next(arg)?
                    .parse()
                    .map_err(|_| i18n::cli::invalid_value(lang, "--chunk"))?
            }
            "--mode" => mode = next(arg)?,
            "--model" => model = next(arg)?,
            "--api-key" => api_key = Some(next(arg)?),
            "--max-tokens" => {
                max_tokens = next(arg)?
                    .parse()
                    .map_err(|_| i18n::cli::invalid_value(lang, "--max-tokens"))?
            }
            other if !other.starts_with('-') => {
                if gguf.is_none() {
                    gguf = Some(PathBuf::from(other));
                } else {
                    return Err(i18n::cli::unexpected_arg(lang, other));
                }
            }
            other => return Err(i18n::cli::unknown_option(lang, other)),
        }
        i += 1;
    }
    let gguf = gguf.ok_or_else(|| i18n::cli::missing_gguf(lang))?;
    if !(1..=8).contains(&slots) {
        return Err(i18n::cli::slots_range(lang).into());
    }
    if context == 0 || context > 262144 {
        return Err(i18n::cli::context_range(lang).into());
    }
    if chunk == 0 || chunk > ikarus_engine::engine::FLASH_ROWS {
        return Err(i18n::cli::chunk_range(lang).into());
    }
    if mode != "fast" && mode != "exact" {
        return Err(i18n::cli::mode_values(lang).into());
    }
    if mtp_head.is_some() {
        verify.get_or_insert(DraftSource::Mtp);
        depth.get_or_insert(3);
    }
    if depth.is_some() && verify.is_none() {
        return Err(i18n::cli::drafts_needs_verify(lang).into());
    }
    if verify.is_some()
        && (!(1..=7).contains(&depth.unwrap_or(1)) || chunk < 2)
    {
        return Err(i18n::cli::verify_range(lang).into());
    }
    Ok(Args {
        lang,
        turn_marks,
        verify: verify.map(|source| (source, depth.unwrap_or(1))),
        bind,
        gguf,
        tokenizer,
        langfix,
        mtp_head,
        mmproj,
        image_max_tokens,
        slots,
        context,
        chunk,
        mode,
        model,
        api_key,
        max_tokens,
    })
}

fn device_id(device: Option<&str>) -> Result<u32, String> {
    match device {
        None | Some("b70") => Ok(ikarus_loader::model::B70),
        Some("b60") => Ok(0xe211),
        _ => Err("IKARUS_DEVICE must be b60 or b70".into()),
    }
}

#[test]
fn explicit_device_no_fallback() {
    assert_eq!(device_id(None), Ok(0xe223));
    assert_eq!(device_id(Some("b70")), device_id(None));
    assert_eq!(device_id(Some("b60")), Ok(0xe211));
    assert!(device_id(Some("")).is_err());
    assert!(device_id(Some("b61")).is_err());
}

type VisionArgs = (PathBuf, (Arc<ikarus_server::vision::Vision>, u32));
fn set_vision(model: &'static Model, engine: &mut Engine<'static>, (path, (vision, pad)): VisionArgs) -> Result<(), String> {
    let vit = ikarus_prefill::vit::Vit::load(&model.device, &path).map_err(|e| format!("mmproj laden: {e}"))?;
    eprintln!("vision encoder: {} MB in RAM", vit.host_bytes() >> 20);
    engine.set_vision(vit, vision.images.clone(), pad).map_err(|e| format!("mmproj: {e}"))
}

/// Mistral 5 Nano: experts in RAM, own engine, KV grows at the cost of the expert pool.
fn nano_adapter(gguf: &std::path::Path, slots: usize, context: usize, chunk: usize, drafts: Option<usize>, turn_marks: bool, head_marker: u32, vision: Option<VisionArgs>) -> Result<Adapter<Nano<'static>>, String> {
    let device = std::env::var_os("IKARUS_DEVICE");
    let id = device_id(device.as_ref().map(|v| v.to_str().unwrap_or("")))?;
    let plan = memory::Plan::card(id, true)?;
    plan.budget()?;
    let model: &'static NanoModel = Box::leak(Box::new(NanoModel::load(gguf, id, 12).map_err(|e| format!("Modell laden: {e}"))?));
    let mut engine = Nano::new(model, chunk, context, slots, true, move || plan.remaining(true)).map_err(|e| format!("Engine bauen: {e}"))?;
    engine.set_mtp(drafts.is_some());
    if let Some((path, (vision, pad))) = vision {
        let vit = ikarus_prefill::pixtral::Pixtral::load(&model.device, &path).map_err(|e| format!("mmproj laden: {e}"))?;
        eprintln!("vision encoder: {} MB in RAM", vit.host_bytes() >> 20);
        engine.set_vision(vit, vision.images.clone(), pad).map_err(|e| format!("mmproj: {e}"))?;
    }
    eprintln!("expert pool: {} of 512 experts per layer in VRAM", engine.pool_slots());
    let image = engine.snapshot_bytes(context);
    let mut adapter = Adapter::new(engine).map_err(|e| format!("Adapter bauen: {e}"))?.with_batching(slots > 1);
    if slots > 1 {
        if !std::env::var("IKARUS_PARK").is_ok_and(|v| v == "0") {
            adapter = adapter.with_dynamic_parking(image).and_then(|a| a.with_shared_head(head_marker)).map_err(String::from)?;
        }
        adapter = with_disk(adapter.with_pressure_spill().with_rest(idle_ram()?), gguf, &[])?;
    }
    if turn_marks { adapter = adapter.with_turn_marks(TURN_MARK_MIN); }
    match drafts {
        Some(n) => adapter
            .with_lookup_chain(!std::env::var("IKARUS_LOOKUP_CHAIN").is_ok_and(|v| v == "0"))
            .with_verification(DraftSource::Mtp, n)
            .map_err(String::from),
        None => Ok(adapter),
    }
}

/// IKARUS_IDLE_RAM_S: seconds until an idle conversation leaves the VRAM for RAM. Unset or empty: only when others need the room.
fn idle_ram() -> Result<Option<std::time::Duration>, String> {
    match std::env::var("IKARUS_IDLE_RAM_S").ok().filter(|v| !v.is_empty()) {
        Some(v) => v.parse().map(|s| Some(std::time::Duration::from_secs(s))).map_err(|_| "IKARUS_IDLE_RAM_S requires whole seconds".into()),
        None => Ok(None),
    }
}

/// Conversations on the SSD, see `ikarus_adapter::DiskOptions`. IKARUS_KV_DISK is the folder, unset or empty turns it off.
fn with_disk<G: Graph>(adapter: Adapter<G>, gguf: &std::path::Path, more: &[Option<&PathBuf>]) -> Result<Adapter<G>, String> {
    let text = |key: &str| std::env::var(key).ok().filter(|v| !v.is_empty());
    let number = |key: &str| text(key).map(|v| v.parse::<u64>().map_err(|_| format!("{key} requires a whole number"))).transpose();
    let Some(dir) = text("IKARUS_KV_DISK") else { return Ok(adapter) };
    let secs = std::time::Duration::from_secs;
    // Default: SSD parking starts at 16K tokens, 24 h (1 day) retention.
    adapter.with_disk(ikarus_adapter::DiskOptions {
        dir: dir.into(),
        limit: number("IKARUS_KV_DISK_GB")?.unwrap_or(50) * 1_000_000_000,
        age: secs(number("IKARUS_KV_DISK_DAYS")?.unwrap_or(1) * 86_400),
        after: number("IKARUS_IDLE_SSD_S")?.map(secs),
        min_tokens: number("IKARUS_KV_DISK_MIN_TOKENS")?.map(|v| v as usize).unwrap_or(16_384),
        tag: model_tag(gguf, more)?,
    })
}
/// Name, size and time of every file that decides what a state means.
fn model_tag(gguf: &std::path::Path, more: &[Option<&PathBuf>]) -> Result<String, String> {
    fn add(p: &std::path::Path, out: &mut Vec<String>) -> std::io::Result<()> {
        let m = std::fs::metadata(p)?;
        if m.is_dir() {
            for f in std::fs::read_dir(p)? { let f = f?.path(); if f.is_file() { add(&f, out)?; } }
            return Ok(());
        }
        let time = m.modified()?.duration_since(std::time::UNIX_EPOCH).map_or(0, |t| t.as_nanos());
        out.push(format!("{} {} {time}", p.display(), m.len()));
        Ok(())
    }
    let mut out = Vec::new();
    let dir = gguf.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let parts = std::fs::read_dir(dir).map_err(|e| e.to_string())?.flatten().map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == "gguf"));
    for p in parts.chain(more.iter().flatten().map(|p| p.to_path_buf())) { add(&p, &mut out).map_err(|e| format!("{}: {e}", p.display()))?; }
    out.sort();
    out.dedup();
    Ok(out.join("\n"))
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let lang = args.lang;
    i18n::set_default_lang(lang);
    let tok = match &args.tokenizer {
        Some(dir) => QwenTokenizer::from_dir(dir),
        None => QwenTokenizer::from_gguf(&args.gguf),
    };
    let tok = match tok {
        Ok(t) => Arc::new(t),
        Err(e) => {
            eprintln!("{}", i18n::cli::tokenizer_load_failed(lang, &e));
            std::process::exit(1);
        }
    };
    eprintln!(
        "{}",
        i18n::cli::tokenizer_loaded(lang, tok.vocab_size(), tok.eos_token_id())
    );

    let vision = args.mmproj.as_ref().map(|_| ikarus_server::vision::Vision::new(args.image_max_tokens, tok.nano())).transpose();
    let pad = if tok.nano() { "[IMG]" } else { "<|image_pad|>" };
    let vision = match (vision, tok.token_id(pad)) {
        (Ok(None), _) => None,
        (Ok(Some(v)), Some(pad)) => Some((Arc::new(v), pad)),
        (Ok(Some(_)), None) => { eprintln!("{}", i18n::cli::tokenizer_missing_pad(lang, pad)); std::process::exit(1); }
        (Err(e), _) => { eprintln!("{e}"); std::process::exit(2); }
    };
    let cfg = ServerConfig {
        vision: vision.as_ref().map(|v| v.0.clone()),
        model: args.model.clone(),
        api_key: args.api_key.clone(),
        context_limit: args.context,
        default_max_tokens: args.max_tokens,
    };
    let slots = args.slots;
    let context = args.context;
    let chunk = args.chunk;
    let gguf = args.gguf.clone();
    let langfix = args.langfix.clone();
    let mtp_head = args.mtp_head.clone();
    let mmproj = args.mmproj.clone().zip(vision);
    let mode_name = args.mode.clone();
    let model_name = args.model.clone();
    // Nano: System und Werkzeuge stehen vor `[/MODEL_SETTINGS]`, danach beginnt das Gespräch.
    let head_marker = if tok.nano() { tok.token_id("[/MODEL_SETTINGS]").unwrap_or(u32::MAX) } else { tok.im_end_id() };
    let head_block = if tok.nano() { Vec::new() } else { [tok.encode("\n", false), tok.encode("<|im_start|>", true), tok.encode("system", false)].concat() };
    let backend = if tok.nano() {
        let drafts = match args.verify {
            None => None,
            Some((DraftSource::Mtp, n @ 1..=3)) => Some(n),
            _ => { eprintln!("{}", i18n::cli::nano_verify(lang)); std::process::exit(2); }
        };
        if langfix.is_some() || mtp_head.is_some() || chunk < 64 || !chunk.is_multiple_of(8) {
            eprintln!("{}", i18n::cli::nano_options(lang));
            std::process::exit(2);
        }
        let marks = args.turn_marks;
        spawn_backend(slots, context, chunk, model_name, move || nano_adapter(&gguf, slots, context, chunk, drafts, marks, head_marker, mmproj))
    } else { spawn_backend(slots, context, chunk, model_name, move || {
        let mut lo = LoadOptions::new(&gguf);
        let device = std::env::var_os("IKARUS_DEVICE");
        lo.pci_device_id = device_id(device.as_ref().map(|v| v.to_str().unwrap_or("")))?;
        lo.releasable_experts = true;
        lo.langfix = langfix;
        lo.mtp_head = mtp_head;
        let mut plan = memory::Plan::begin(&mut lo)?;
        // Checked on the plan: Flash-Next lends the encoder a part of its expert pool instead.
        if let (Some(plan), Some((path, _))) = (&mut plan, &mmproj) && !plan.offload {
            let file = std::fs::metadata(path).map_err(|e| format!("mmproj: {e}"))?.len() as usize;
            plan.reserve(file + ikarus_prefill::vit::Vit::scratch(args.image_max_tokens * 4));
        }
        let grow = match std::env::var("IKARUS_KV_GROW").as_deref() {
            Ok("1") => Some(plan.clone().ok_or("IKARUS_KV_GROW requires IKARUS_MEMORY_AUTO=1")?),
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("IKARUS_KV_GROW must be 0 or 1".into()),
        };
        let model = Model::load(&lo).map_err(|e| format!("Modell laden: {e}"))?;
        // Serverprozess lebt bis zum Prozessende; das geleakte Modell hält die
        // Engine-/Resident-Referenzen für die gesamte Laufzeit gültig.
        let model: &'static Model = Box::leak(Box::new(model));
        let mode = if mode_name == "exact" {
            Mode::Exact
        } else {
            Mode::Fast
        };
        // Active pressure handling is opt-in and needs releasable KV pages.
        let spill = match std::env::var("IKARUS_KV_SPILL").as_deref() {
            Ok("1") if grow.is_some() => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("IKARUS_KV_SPILL requires 0 or 1 and growing KV".into()),
        };
        if model.offload.is_some() {
            // Experts in RAM. The engine enables the MTP head itself, before the pool takes the rest of the VRAM.
            // With several slots the KV always grows, at the cost of the pool.
            if matches!(args.verify, Some((DraftSource::Mtp, _))) && lo.mtp_head.is_none() { return Err("Flash-Next drafts with --mtp-head FOLDER".into()); }
            let plan = plan.ok_or("memory plan missing")?;
            let mut engine = Engine::new_offloaded_slots(model, chunk, context, slots, move || plan.remaining(true)).map_err(|e| format!("Engine bauen: {e}"))?;
            eprintln!("expert pool: {} of 512 experts per layer in VRAM", engine.pool_slots().unwrap_or(0));
            if let Some(v) = mmproj { set_vision(model, &mut engine, v)?; }
            let mut resident = Resident::new(engine, slots).map_err(|e| format!("Resident bauen: {e}"))?;
            if resident.mtp_enabled() { resident.mtp_enable().map_err(|e| format!("MTP: {e}"))?; }
            if slots > 1 { resident.prepare_slots().map_err(|e| format!("Batch: {e}"))?; }
            let image = resident.snapshot_bytes(context).map_err(|e| format!("Snapshot: {e}"))?;
            let mut adapter = Adapter::new(resident).map_err(|e| format!("Adapter bauen: {e}"))?.with_batching(slots > 1);
            if slots > 1 {
                // Idle conversations and overflowing slots go to RAM, as far as IKARUS_RAM_LIMIT_GB allows.
                if !std::env::var("IKARUS_PARK").is_ok_and(|v| v == "0") {
                    adapter = adapter.with_dynamic_parking(image).and_then(|a| a.with_shared_head(head_marker)).map_err(String::from)?.with_head_block(head_block);
                }
                adapter = with_disk(adapter.with_pressure_spill().with_rest(idle_ram()?), &gguf, &[lo.langfix.as_ref(), lo.mtp_head.as_ref()])?;
            }
            let adapter = if args.turn_marks { adapter.with_turn_marks(TURN_MARK_MIN) } else { adapter };
            return match args.verify {
                Some((source, depth)) => adapter
                    .with_lookup_chain(!std::env::var("IKARUS_LOOKUP_CHAIN").is_ok_and(|v| v == "0"))
                    .with_verification(source, depth).map_err(String::from),
                None => Ok(adapter),
            };
        }
        let build = if plan.is_some() { Engine::new_budgeted } else { Engine::new };
        let mut engine = match grow {
            Some(plan) => Engine::new_growing(model, chunk, context, mode, move || plan.remaining(true)),
            None => build(model, chunk, context, mode),
        }.map_err(|e| format!("Engine bauen: {e}"))?;
        if let Some(v) = mmproj { set_vision(model, &mut engine, v)?; }
        let slots = if let Some(plan) = &plan {
            if matches!(args.verify, Some((DraftSource::Mtp, _))) {
                engine.mtp_enable().map_err(|e| format!("MTP: {e}"))?;
            }
            engine.prepare_memory(args.verify.is_some()).map_err(|e| format!("Device buffers: {e}"))?;
            plan.slots(slots, &engine)?
        } else { slots };
        let mut resident = Resident::new(engine, slots)
            .map_err(|e| format!("Resident bauen: {e}"))?
            .with_decode_gemv(true);
        // Experimental. Keep all allocations and model changes opt-in.
        if matches!(args.verify, Some((DraftSource::Mtp, _))) {
            resident.mtp_enable().map_err(|e| format!("MTP: {e}"))?;
        }
        if let Some(plan) = &plan {
            resident.prepare_slots().map_err(|e| format!("Batch: {e}"))?;
            plan.check()?;
        }
        let image_limit = if plan.is_some()
            && std::env::var("IKARUS_PARK").as_deref() == Ok("1")
        {
            resident.snapshot_bytes(context).map_err(|e| format!("Snapshot: {e}"))?
        } else { 128 << 20 };
        let adapter = Adapter::new(resident)
            .map_err(|e| format!("Adapter bauen: {e}"))?
            .with_batching(true);
        let adapter = if std::env::var("IKARUS_PARK").as_deref() == Ok("1") {
            let fixed = |a: Adapter<Resident<'static>>, n| {
                if plan.is_some() { a.with_budgeted_parking(n, image_limit) }
                else { a.with_parking(n, image_limit) }
            };
            match std::env::var("IKARUS_PARK_IMAGES").as_deref() {
                Ok("16") | Err(std::env::VarError::NotPresent) => fixed(adapter, 16),
                Ok("8") => fixed(adapter, 8),
                Ok("auto") => adapter.with_dynamic_parking(image_limit),
                _ => return Err("IKARUS_PARK_IMAGES must be 8, 16 or auto".into()),
            }.map_err(String::from)?
        } else { adapter };
        let adapter = if std::env::var("IKARUS_SHARED_HEAD").as_deref() == Ok("1") {
            adapter.with_shared_head(head_marker).map_err(String::from)?.with_head_block(head_block)
        } else { adapter };
        let adapter = if spill { with_disk(adapter.with_pressure_spill().with_rest(idle_ram()?), &gguf, &[lo.langfix.as_ref(), lo.mtp_head.as_ref()])? } else { adapter };
        let adapter = if args.turn_marks { adapter.with_turn_marks(TURN_MARK_MIN) } else { adapter };
        match args.verify {
            Some((source, depth)) => adapter
                .with_verification(source, depth)
                .map(|a| a.with_lookup_chain(!std::env::var("IKARUS_LOOKUP_CHAIN").is_ok_and(|v| v == "0")))
                .map_err(String::from),
            None => Ok(adapter),
        }
    }) };
    let backend = match backend {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{}", i18n::cli::backend_start_failed(lang, &e));
            std::process::exit(1);
        }
    };

    let listener = match TcpListener::bind(&args.bind) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{}", i18n::cli::bind_failed(lang, &args.bind, &e));
            std::process::exit(1);
        }
    };
    // Always on. It shows prompts, so only this machine gets it.
    if !listener.local_addr().is_ok_and(|a| a.ip().is_loopback()) {
        eprintln!("{}", i18n::cli::monitor_disabled_remote(lang, &args.bind));
    } else {
        // Gewählte Zielkarte (B70/B60) an den Monitor durchreichen für VRAM, Temperatur, Leistung & kJ/Token.
        let dev_env = std::env::var_os("IKARUS_DEVICE");
        let pci_id = device_id(dev_env.as_ref().and_then(|v| v.to_str())).ok();
        backend.enable_monitor_with_device(
            match args.verify {
                Some((DraftSource::Mtp, k)) => format!("MTP · K={k}"),
                Some((DraftSource::Lookup, k)) => format!("Lookup · K={k}"),
                None => "RAW".into(),
            },
            pci_id,
        );
    }
    let slots = backend.slots();
    let alive = backend.alive_flag();
    let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
    install_signal_handlers();
    let (addr, http_handle) =
        match start_server_with_shutdown(listener, backend, tok, cfg, Arc::clone(&shutdown)) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("HTTP-Server: {e}");
                std::process::exit(1);
            }
        };
    println!("{}", i18n::cli::listening(lang, &addr));
    if addr.ip().is_loopback() { println!("Monitor:            http://{addr}/"); }
    println!("OpenAI base URL:    http://{addr}/v1");
    println!("Claude Code:        ANTHROPIC_BASE_URL=http://{addr} ANTHROPIC_API_KEY=ikarus");
    println!(
        "{}",
        i18n::cli::model_summary(lang, &args.model, slots, args.context, args.chunk)
    );
    // Hauptthread überwacht Backend-Worker sowie SIGINT/SIGTERM für sauberes Herunterfahren.
    while alive.load(std::sync::atomic::Ordering::Acquire)
        && !SIGNAL_SHUTDOWN.load(std::sync::atomic::Ordering::Acquire)
    {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if SIGNAL_SHUTDOWN.load(std::sync::atomic::Ordering::Acquire) {
        eprintln!("{}", i18n::cli::shutdown_signal(lang));
        shutdown.store(true, std::sync::atomic::Ordering::Release);
        let _ = http_handle.join();
        std::process::exit(0);
    }
    eprintln!("{}", i18n::cli::backend_exited(lang));
    std::process::exit(1);
}

static SIGNAL_SHUTDOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "C" fn handle_shutdown_signal(_sig: i32) {
    SIGNAL_SHUTDOWN.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(unix)]
fn install_signal_handlers() {
    unsafe extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    // SAFETY: `handle_shutdown_signal` führt nur ein async-signal-sicheres AtomicBool::store aus.
    unsafe {
        signal(SIGINT, handle_shutdown_signal);
        signal(SIGTERM, handle_shutdown_signal);
    }
}

#[cfg(not(unix))]
fn install_signal_handlers() {}
