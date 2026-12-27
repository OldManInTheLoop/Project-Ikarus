//! OpenAI- und Anthropic-/Claude-Code-Protokoll: Request-Parsing, Prompt-
//! Erzeugung, Sampler-/Stop-Parameter und gemeinsame Generationsausführung.

use crate::backend::{BackendEvent, BackendHandle};
use crate::template::{self, ChatMessage, ParsedCompletion, TemplateError, ToolSpec};
use crate::tokenizer::QwenTokenizer;
use crate::trace;
use ikarus_sampler::SamplingParams;
use ikarus_scheduler::{ClientId, FinishReason, NewRequest, Priority, StopPolicy, Usage};
use serde_json::Value;
use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub message: String,
    /// OpenAI `error.code`, for cases clients handle themselves.
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn new(status: u16, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            message: message.into(),
            code: None,
        }
    }
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", message)
    }
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(500, "api_error", message)
    }
}

impl From<TemplateError> for ApiError {
    fn from(e: TemplateError) -> Self {
        Self::bad_request(e.0)
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model: String,
    pub api_key: Option<String>,
    pub context_limit: usize,
    pub default_max_tokens: usize,
    /// Bilder annehmen (`--mmproj`).
    pub vision: Option<std::sync::Arc<crate::vision::Vision>>,
}

#[derive(Debug, Clone)]
pub struct PreparedChat {
    pub request: NewRequest,
    pub prompt_tokens: usize,
    pub effort: String,
    pub thinking_open: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub text_stops: Vec<String>,
    pub tools_present: bool,
    pub tools: Vec<ToolSpec>,
    pub model: String,
    pub max_new_tokens: usize,
    /// HTTP-Trace-Metadaten (0/None wenn nicht gesetzt; Trace bleibt opt-in).
    pub trace_recv_ns: u64,
    pub trace_parsed_ns: u64,
    pub trace_tool_round: u32,
    pub trace_assistant_turns: u32,
    /// Hält die Bilddaten bis zum Ende der Anfrage.
    pub images: Vec<ikarus_engine::images::Image>,
}

#[derive(Debug, Clone)]
pub struct PreparedCompletion {
    pub request: NewRequest,
    pub prompt_tokens: usize,
    pub stream: bool,
    pub include_usage: bool,
    pub text_stops: Vec<String>,
    pub model: String,
    pub trace_recv_ns: u64,
    pub trace_parsed_ns: u64,
}

fn get_usize(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|x| x as usize)
}
fn get_f32(v: &Value, key: &str) -> Option<f32> {
    v.get(key).and_then(Value::as_f64).map(|x| x as f32)
}
fn get_bool(v: &Value, key: &str) -> Option<bool> {
    v.get(key).and_then(Value::as_bool)
}
fn get_string(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(Value::as_str).map(str::to_string)
}

/// Text ohne Vorlage. Nano beginnt immer mit `<s>` (`add_bos_token`).
fn raw_prompt(tok: &QwenTokenizer, text: &str) -> Vec<u32> {
    let mut ids = if tok.nano() { tok.encode("<s>", true) } else { Vec::new() };
    ids.extend(tok.encode(text, false));
    ids
}

/// Nano kennt low, high und max und denkt immer; ohne Angabe gilt Mistrals Vorgabe high. `nano::render` ordnet den Rest zu.
fn effort_for(tok: &QwenTokenizer, body: &Value, anthropic: bool) -> String {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|o| o.get(k));
    let named = kw("reasoning_effort").or(body.get("reasoning_effort")).is_some_and(Value::is_string);
    let switched = kw("enable_thinking").or(body.get("enable_thinking")).is_some_and(Value::is_boolean)
        || anthropic && body.get("thinking").is_some_and(Value::is_object);
    if tok.nano() && !named && !switched { return "high".into(); }
    resolve_effort(body, anthropic)
}

fn resolve_effort(body: &Value, anthropic: bool) -> String {
    let mut effort: Option<String> = get_string(body, "reasoning_effort");
    let mut enable: Option<bool> = get_bool(body, "enable_thinking");
    if let Some(kw) = body.get("chat_template_kwargs").and_then(Value::as_object) {
        if let Some(e) = kw.get("reasoning_effort").and_then(Value::as_str) {
            effort = Some(e.to_string());
        }
        if let Some(e) = kw.get("enable_thinking").and_then(Value::as_bool) {
            enable = Some(e);
        }
    }
    if anthropic {
        // Anthropic `thinking: {type:"enabled", budget_tokens:...}` aktiviert
        // den Qwen4-Thinking-Pfad; standardmäßig bleibt er aus (schneller und
        // für Claude Codes Tool-Schleifen direkt nutzbar).
        let thinking_on = body
            .get("thinking")
            .and_then(Value::as_object)
            .and_then(|o| o.get("type"))
            .and_then(Value::as_str)
            == Some("enabled");
        if !thinking_on && effort.is_none() && enable.is_none() {
            return "off".into();
        }
        if thinking_on && enable.is_none() {
            enable = Some(true);
        }
    }
    // Names other APIs use for levels this template does not have.
    let effort = effort.map(|e| match e.as_str() {
        "none" | "minimal" => "off".into(),
        "max" => "xhigh".into(),
        _ => e,
    });
    match (enable, effort.as_deref()) {
        (Some(false), _) => "off".into(),
        (Some(true), Some("off")) => "high".into(),
        (Some(true), Some(e)) if matches!(e, "low" | "medium" | "high" | "xhigh") => e.into(),
        (Some(true), _) => "high".into(),
        (None, Some(e)) if matches!(e, "off" | "low" | "medium" | "high" | "xhigh") => e.into(),
        (None, _) => "off".into(),
    }
}

fn text_stops(stop: Option<&Value>, list_only: bool) -> Result<Vec<String>, ApiError> {
    let values = match stop {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(v @ Value::String(_)) if !list_only => std::slice::from_ref(v),
        Some(Value::Array(a)) => a.as_slice(),
        _ => return Err(ApiError::bad_request("Invalid stop format")),
    };
    let mut out = Vec::new();
    for v in values {
        let value = v
            .as_str()
            .ok_or_else(|| ApiError::bad_request("Expected stop string"))?;
        if !value.is_empty() {
            out.push(value.to_owned());
        }
    }
    Ok(out)
}

fn eos_tokens(tok: &QwenTokenizer) -> Vec<u32> {
    let mut out = vec![tok.eos_token_id()];
    for id in [
        tok.im_end_id(),
        tok.token_id("<|endoftext|>").unwrap_or(u32::MAX),
    ] {
        if id != u32::MAX && !out.contains(&id) {
            out.push(id);
        }
    }
    out
}

/// Empfohlene Werte der Modellkarten (temperature, top_p, top_k, min_p).
fn card_sampling(nano: bool) -> (f32, f32, usize, f32) {
    if nano { (1.0, 1.0, 0, 0.005) } else { (1.0, 0.95, 20, 0.0) }
}

/// Werte, die der Client nicht mitschickt, kommen von der Modellkarte. Verlangt er Temperatur 0, bleibt der Rest neutral.
fn build_sampling(body: &Value, nano: bool) -> Result<SamplingParams, ApiError> {
    let card = card_sampling(nano);
    let temperature = get_f32(body, "temperature").unwrap_or(card.0);
    let (_, card_p, card_k, card_min) = if temperature == 0.0 { (0.0, 1.0, 0, 0.0) } else { card };
    let top_p = get_f32(body, "top_p").unwrap_or(card_p);
    let top_k = get_usize(body, "top_k").unwrap_or(card_k);
    let presence = get_f32(body, "presence_penalty").unwrap_or(0.0);
    let frequency = get_f32(body, "frequency_penalty").unwrap_or(0.0);
    let repetition = get_f32(body, "repetition_penalty").unwrap_or(1.0);
    let penalty_last_n = get_usize(body, "penalty_last_n").unwrap_or(64);
    let candidate_cap = get_usize(body, "candidate_cap").unwrap_or(64);
    // The HTTP response has no token scores. Reject requests before sending
    // SSE headers, including numeric logprobs=0 (score the selected token).
    if !matches!(body.get("logprobs"), None | Some(Value::Null | Value::Bool(false))) {
        return Err(ApiError::bad_request("logprobs wird nicht unterstützt"));
    }
    if body.get("top_logprobs").is_some_and(|v| !v.is_null() && v.as_u64() != Some(0)) {
        return Err(ApiError::bad_request("top_logprobs wird nicht unterstützt"));
    }
    let params = SamplingParams {
        temperature,
        top_k,
        top_p,
        min_p: get_f32(body, "min_p").unwrap_or(card_min),
        presence_penalty: presence,
        frequency_penalty: frequency,
        repetition_penalty: repetition,
        penalty_last_n,
        logprobs: false,
        candidate_cap,
        shared_noise: nano,
    };
    params
        .validate()
        .map_err(|e| ApiError::bad_request(format!("Sampling-Parameter: {e}")))?;
    Ok(params)
}

// SDKs may serialize omitted limits as null. Validate even a shadowed limit
// so a typo cannot silently select the server default or another budget.
fn output_limit(body: &Value, default: usize, openai: bool) -> Result<usize, ApiError> {
    let read = |key: &str| match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .map(Some)
            .ok_or_else(|| ApiError::bad_request(format!("{key} muss eine ganze Zahl ab 1 sein"))),
    };
    let limit = read("max_tokens")?;
    let completion = read("max_completion_tokens")?;
    if !openai && completion.is_some() {
        return Err(ApiError::bad_request("Bitte max_tokens statt max_completion_tokens verwenden"));
    }
    Ok(completion.or(limit).unwrap_or(default))
}

fn clamp_max_new(requested: usize, prompt: usize, context: usize) -> Result<usize, ApiError> {
    if prompt == 0 {
        return Err(ApiError::bad_request("Prompt ist leer"));
    }
    if prompt >= context {
        // Agents compact their history when they recognise one of these two phrases.
        let mut e = ApiError::bad_request(format!(
            "prompt is too long: {prompt} tokens > {context} maximum. This model's maximum context length is {context} tokens."
        ));
        e.code = Some("context_length_exceeded");
        return Err(e);
    }
    if requested == 0 {
        return Err(ApiError::bad_request("max_tokens muss mindestens 1 sein"));
    }
    Ok(requested.min(context - prompt))
}

/// OpenAI `/v1/chat/completions`.
pub fn parse_openai_chat(
    body: &Value,
    tok: &QwenTokenizer,
    cfg: &ServerConfig,
    client_id: ClientId,
) -> Result<PreparedChat, ApiError> {
    let (body, images) = crate::vision::take_images(body, cfg.vision.as_deref())?;
    let body = &*body;
    let messages = template::openai_messages(
        body.get("messages")
            .ok_or_else(|| ApiError::bad_request("messages fehlt"))?,
    )?;
    if messages.is_empty() {
        return Err(ApiError::bad_request("messages ist leer"));
    }
    let tool_choice_none = match body.get("tool_choice") {
        Some(Value::String(s)) => s == "none",
        Some(Value::Object(o)) => o.get("type").and_then(Value::as_str) == Some("none"),
        _ => false,
    };
    let tools: Vec<ToolSpec> = if tool_choice_none {
        Vec::new()
    } else if let Some(t) = body.get("tools") {
        template::openai_tools(t)?
    } else {
        Vec::new()
    };
    let effort = effort_for(tok, body, false);
    let prompt_ids = template::encode_chat_prompt_with(tok, &effort, &messages, &tools, &images);
    let prompt_tokens = prompt_ids.len();
    let requested = output_limit(body, cfg.default_max_tokens, true)?;
    let max_new = clamp_max_new(requested, prompt_tokens, cfg.context_limit)?;
    let sampling = build_sampling(body, tok.nano())?;
    let text_stops = text_stops(body.get("stop"), false)?;
    let thinking_open = effort != "off";
    let stream = get_bool(body, "stream").unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // Client aliases do not change the single model advertised by /v1/models.
    let model = cfg.model.clone();
    let seed = body.get("seed").and_then(Value::as_u64).unwrap_or(1);
    let mut request = NewRequest::new(client_id, prompt_ids, max_new);
    request.seed = seed;
    request.sampling = sampling;
    request.stop = StopPolicy {
        eos_tokens: eos_tokens(tok),
        stop_sequences: vec![],
    };
    request.priority = Priority::default();
    let (trace_tool_round, trace_assistant_turns) = if trace::enabled() {
        trace::chat_meta(&messages)
    } else {
        (0, 0)
    };
    Ok(PreparedChat {
        request,
        text_stops,
        prompt_tokens,
        effort,
        thinking_open,
        stream,
        include_usage,
        tools_present: !tools.is_empty(),
        tools,
        model,
        max_new_tokens: max_new,
        trace_recv_ns: 0,
        trace_parsed_ns: 0,
        trace_tool_round,
        trace_assistant_turns,
        images,
    })
}

/// Anthropic `/v1/messages` (Claude Code) und `/v1/messages/count_tokens`.
pub fn parse_anthropic_messages(
    body: &Value,
    tok: &QwenTokenizer,
    cfg: &ServerConfig,
    client_id: ClientId,
    count_only: bool,
) -> Result<PreparedChat, ApiError> {
    let (body, images) = crate::vision::take_images(body, cfg.vision.as_deref())?;
    let body = &*body;
    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(system) = body.get("system") {
        let text = template::content_text(Some(system));
        if !text.is_empty() {
            messages.push(ChatMessage {
                role: "system".into(),
                content: text,
                reasoning: String::new(),
                tool_calls: Vec::new(),
            });
        }
    }
    let mut convo = template::anthropic_messages(
        body.get("messages")
            .ok_or_else(|| ApiError::bad_request("messages fehlt"))?,
    )?;
    messages.append(&mut convo);
    if messages.is_empty() {
        return Err(ApiError::bad_request("messages ist leer"));
    }
    let tool_choice_none = match body.get("tool_choice") {
        Some(Value::Object(o)) => o.get("type").and_then(Value::as_str) == Some("none"),
        Some(Value::String(s)) => s == "none",
        _ => false,
    };
    let tools: Vec<ToolSpec> = if tool_choice_none {
        Vec::new()
    } else if let Some(t) = body.get("tools") {
        template::anthropic_tools(t)?
    } else {
        Vec::new()
    };
    let effort = effort_for(tok, body, true);
    let prompt_ids = template::encode_chat_prompt_with(tok, &effort, &messages, &tools, &images);
    let prompt_tokens = prompt_ids.len();
    // Client aliases do not change the single model advertised by /v1/models.
    let model = cfg.model.clone();
    if count_only {
        let request = NewRequest::new(client_id, prompt_ids, 1);
        return Ok(PreparedChat {
            request,
            text_stops: Vec::new(),
            prompt_tokens,
            effort: effort.clone(),
            thinking_open: effort != "off",
            stream: false,
            include_usage: false,
            tools_present: !tools.is_empty(),
            tools,
            model,
            max_new_tokens: 1,
            trace_recv_ns: 0,
            trace_parsed_ns: 0,
            trace_tool_round: 0,
            trace_assistant_turns: 0,
            images,
        });
    }
    let requested = output_limit(body, cfg.default_max_tokens, false)?;
    let max_new = clamp_max_new(requested, prompt_tokens, cfg.context_limit)?;
    let sampling = build_sampling(body, tok.nano())?;
    let text_stops = text_stops(body.get("stop_sequences"), true)?;
    let thinking_open = effort != "off";
    let stream = get_bool(body, "stream").unwrap_or(false);
    let seed = body.get("seed").and_then(Value::as_u64).unwrap_or(1);
    let mut request = NewRequest::new(client_id, prompt_ids, max_new);
    request.seed = seed;
    request.sampling = sampling;
    request.stop = StopPolicy {
        eos_tokens: eos_tokens(tok),
        stop_sequences: vec![],
    };
    request.priority = Priority::default();
    let (trace_tool_round, trace_assistant_turns) = if trace::enabled() {
        trace::chat_meta(&messages)
    } else {
        (0, 0)
    };
    Ok(PreparedChat {
        request,
        text_stops,
        prompt_tokens,
        effort,
        thinking_open,
        stream,
        include_usage: false,
        tools_present: !tools.is_empty(),
        tools,
        model,
        max_new_tokens: max_new,
        trace_recv_ns: 0,
        trace_parsed_ns: 0,
        trace_tool_round,
        trace_assistant_turns,
        images,
    })
}

/// OpenAI `/v1/completions` (Prompt-Completion ohne Chat-Template).
pub fn parse_openai_completion(
    body: &Value,
    tok: &QwenTokenizer,
    cfg: &ServerConfig,
    client_id: ClientId,
) -> Result<PreparedCompletion, ApiError> {
    // This route emits one choice. Never silently drop other prompts.
    let prompt = match body.get("prompt") {
        Some(Value::Array(arr)) if arr.len() == 1 => arr[0].as_str(),
        value => value.and_then(Value::as_str),
    }
    .ok_or_else(|| ApiError::bad_request("prompt muss genau einen Text enthalten"))?;
    let prompt_ids = raw_prompt(tok, prompt);
    let prompt_tokens = prompt_ids.len();
    let requested = output_limit(body, cfg.default_max_tokens, true)?;
    let max_new = clamp_max_new(requested, prompt_tokens, cfg.context_limit)?;
    let sampling = build_sampling(body, tok.nano())?;
    let text_stops = text_stops(body.get("stop"), false)?;
    let stream = get_bool(body, "stream").unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // Client aliases do not change the single model advertised by /v1/models.
    let model = cfg.model.clone();
    let seed = body.get("seed").and_then(Value::as_u64).unwrap_or(1);
    let mut request = NewRequest::new(client_id, prompt_ids, max_new);
    request.seed = seed;
    request.sampling = sampling;
    request.stop = StopPolicy {
        eos_tokens: eos_tokens(tok),
        stop_sequences: vec![],
    };
    request.priority = Priority::default();
    Ok(PreparedCompletion {
        request,
        text_stops,
        prompt_tokens,
        stream,
        include_usage,
        model,
        trace_recv_ns: 0,
        trace_parsed_ns: 0,
    })
}

#[derive(Debug, Clone)]
pub struct Generation {
    pub prompt_tokens: usize,
    pub generated_ids: Vec<u32>,
    pub raw: String,
    pub parsed: ParsedCompletion,
    pub finish: FinishReason,
    pub stop_sequence: Option<String>,
    pub usage: Usage,
}

use crate::incremental::{Part, Preview, Stops};
use std::time::Instant;

pub(crate) enum Update<'a> {
    Poll,
    Delta(Part, &'a str),
}

struct Pending(Option<crate::backend::CancelHandle>);
impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(c) = self.0.take() {
            c.cancel();
        }
    }
}

pub fn run_generation(
    backend: &BackendHandle,
    tok: &QwenTokenizer,
    prepared: PreparedChat,
    client_id: ClientId,
    endpoint: &'static str,
) -> Result<Generation, ApiError> {
    generate_with(backend, tok, prepared, client_id, endpoint, |_| Ok(()))
}

/// One path for SSE and JSON. Never publish an ambiguous suffix. On failure
/// drop the per-submission guard even before the scheduler assigns an ID.
pub(crate) fn generate_with(
    backend: &BackendHandle,
    tok: &QwenTokenizer,
    prepared: PreparedChat,
    client_id: ClientId,
    endpoint: &'static str,
    mut update: impl FnMut(Update<'_>) -> Result<(), ApiError>,
) -> Result<Generation, ApiError> {
    let prompt_tokens = prepared.prompt_tokens;
    let monitor = backend.monitor.get();
    if let Some(m) = monitor {
        let text = tok.decode(&prepared.request.tokens);
        m.update(client_id, |r| {
            r["prompt_tokens"] = prompt_tokens.into();
            r["formatted_prompt"] = crate::monitor::clip(&text).into();
        });
    }
    let prompt_hash = trace::digest(&prepared.request.tokens);
    let thinking_open = prepared.thinking_open;
    let tools = prepared.tools;
    let recv_ns = prepared.trace_recv_ns;
    let parsed_ns = prepared.trace_parsed_ns;
    let tool_round = prepared.trace_tool_round;
    let assistant_turns = prepared.trace_assistant_turns;
    let stream = prepared.stream;
    let tools_present = prepared.tools_present;
    let marks = crate::nano::Marks::of(tok);
    let mut preview = (stream || !prepared.text_stops.is_empty()).then(|| {
        let mut p = if marks.is_some() { Preview::nano() } else { Preview::new(thinking_open) };
        p.gate = crate::incremental::TextGate::new(&prepared.text_stops);
        p
    });
    let mut stops = Stops::new(&prepared.request.stop.stop_sequences);
    let mut published = 0;
    let mut poll = Instant::now();
    let mut progress = poll;
    let submitted_ns = trace::now_ns();
    let (rx, cancel) = backend
        .submit_cancellable(prepared.request)
        .map_err(|msg| ApiError::new(503, "server_error", msg))?;
    let mut pending = Pending(Some(cancel));
    let mut live_bytes = Vec::new();
    let mut generated_ids = Vec::new();
    let mut guard = crate::loop_guard::Mode::configured();
    let mut scheduler_request: Option<u64> = None;
    let mut first_token_ns: Option<u64> = None;
    let (mut finish, usage) = 'events: loop {
        if poll.elapsed() >= Duration::from_millis(200) {
            update(Update::Poll)?;
            poll = Instant::now();
        }
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(BackendEvent::Submitted { request_id }) => {
                scheduler_request = Some(request_id);
            }
            Ok(BackendEvent::Token { token, cached, .. }) => {
                if first_token_ns.is_none() {
                    first_token_ns = Some(trace::now_ns());
                }
                progress = Instant::now();
                generated_ids.push(token);
                if let Some(m) = monitor {
                    let n = generated_ids.len();
                    if live_bytes.len() < 32768 {
                        live_bytes.extend(tok.decode_token_bytes(token));
                    }
                    m.update(client_id, |r| {
                        r["completion_tokens"] = n.into();
                        if n == 1 || n % 8 == 0 {
                            r["output"] =
                                crate::monitor::clip(&String::from_utf8_lossy(&live_bytes)).into();
                        }
                    });
                }
                if let Some(preview) = &mut preview {
                    let ready = generated_ids.len() - stops.hold(token);
                    for &id in &generated_ids[published..ready] {
                        if let Some(m) = marks.and_then(|m| m.get(id)) {
                            preview.mark(m);
                            continue;
                        }
                        preview.push(&tok.decode_token_bytes(id), |kind, text| {
                            if stream {
                                update(Update::Delta(kind, text))
                            } else {
                                Ok(())
                            }
                        })?;
                    }
                    if preview.gate.hit.is_some() {
                        // Internal cancellation releases the slot. Ignore queued verify
                        // tokens and cancellation acknowledgments beyond the match.
                        if let Some(c) = pending.0.take() {
                            c.cancel();
                        }
                        break 'events (FinishReason::Stop, Usage { prompt_tokens, cached_prompt_tokens: cached, generated_tokens: generated_ids.len() });
                    }
                    published = ready;
                }
                if guard != crate::loop_guard::Mode::Off {
                    if let Some(period) = crate::loop_guard::period(&generated_ids) {
                        let count = generated_ids.len();
                        eprintln!("IKARUS_LOOP request={client_id:?} mode={guard:?} tokens={count} period={period}");
                        if guard == crate::loop_guard::Mode::Abort {
                            // Pending::drop cancels only this request. Never parse a
                            // truncated tool call or report a successful completion.
                            return Err(ApiError::new(
                                422,
                                "generation_loop",
                                format!("Repeated output at token {count} (period {period})"),
                            ));
                        }
                        guard = crate::loop_guard::Mode::Off;
                    }
                }
            }
            Ok(BackendEvent::Finished {
                reason,
                usage,
                trim_tokens,
            }) => {
                pending.0 = None;
                let keep = generated_ids
                    .len()
                    .checked_sub(trim_tokens)
                    .filter(|&n| n >= published)
                    .ok_or_else(|| ApiError::internal("Invalid stop suffix"))?;
                generated_ids.truncate(keep);
                break (reason, usage);
            }
            // Nobody but the server itself cancels while the client is still being served.
            Ok(BackendEvent::Cancelled) if !backend.is_accepting() => {
                return Err(ApiError::new(503, "server_error", "Server wird beendet"));
            }
            Ok(BackendEvent::Cancelled) => {
                return Err(ApiError::new(
                    499,
                    "request_cancelled",
                    "Anfrage abgebrochen",
                ));
            }
            Ok(BackendEvent::Busy { message }) => {
                return Err(ApiError::new(503, "server_error", message));
            }
            Ok(BackendEvent::Failed { message }) => return Err(ApiError::internal(message)),
            Err(RecvTimeoutError::Timeout) if progress.elapsed() < Duration::from_secs(600) => {
                continue;
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(ApiError::internal(
                    "Zeitüberschreitung beim Warten auf die Generierung",
                ));
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(ApiError::internal("Backend hat die Anfrage beendet"));
            }
        }
    };
    let terminal_ns = trace::now_ns();
    let raw = tok.decode(&generated_ids);
    let (parsed, stop_sequence) = match &marks {
        Some(m) => crate::nano::parse(tok, m, &generated_ids, &prepared.text_stops),
        None => template::parse_with_stops(&raw, thinking_open, &tools, &prepared.text_stops),
    };
    if stop_sequence.is_some() {
        finish = FinishReason::Stop;
    }
    if trace::enabled() {
        trace::emit(serde_json::json!({
            "event":"request",
            "http_request":client_id,
            "request":scheduler_request,
            "endpoint":endpoint,
            "stream":stream,
            "tools":tools_present,
            "tool_round":tool_round,
            "assistant_turns":assistant_turns,
            "recv_ns":recv_ns,
            "parsed_ns":parsed_ns,
            "submitted_ns":submitted_ns,
            "first_token_ns":first_token_ns,
            "terminal_ns":terminal_ns,
            "request_ns":terminal_ns.saturating_sub(recv_ns),
            "parse_ns":parsed_ns.saturating_sub(recv_ns),
            "submit_to_first_token_ns":first_token_ns.map(|t| t.saturating_sub(submitted_ns)),
            "first_token_to_terminal_ns":first_token_ns.map(|t| terminal_ns.saturating_sub(t)),
            "prompt_tokens":prompt_tokens,
            "prompt_digest":prompt_hash,"token_digest":trace::digest(&generated_ids),
            "generated_tokens":generated_ids.len(),
            "finish":format!("{finish:?}"),
            "status":"ok"
        }));
    }
    let mut usage = usage;
    if usage.prompt_tokens == 0 {
        usage.prompt_tokens = prompt_tokens;
    }
    if usage.generated_tokens == 0 {
        usage.generated_tokens = generated_ids.len();
    }
    if let Some(preview) = preview.filter(|_| stream) {
        let (r, t) = preview
            .remaining(&parsed)
            .ok_or_else(|| ApiError::internal("Inconsistent streaming prefix"))?;
        if !r.is_empty() {
            update(Update::Delta(Part::Reasoning, r))?;
        }
        if !t.is_empty() {
            update(Update::Delta(Part::Text, t))?;
        }
    }
    let generation = Generation {
        prompt_tokens,
        generated_ids,
        raw,
        parsed,
        stop_sequence,
        finish,
        usage,
    };
    if let Some(m) = monitor {
        let first = first_token_ns.unwrap_or(terminal_ns);
        m.done(
            client_id,
            &generation,
            first.saturating_sub(submitted_ns) as f64 / 1e6,
            terminal_ns.saturating_sub(first) as f64 / 1e6,
        );
    }
    Ok(generation)
}

pub fn parse_openai_completion_run(
    body: &Value,
    tok: &QwenTokenizer,
    cfg: &ServerConfig,
    backend: &BackendHandle,
    client_id: ClientId,
    recv_ns: u64,
) -> Result<(PreparedCompletion, Generation), ApiError> {
    let mut prepared = parse_openai_completion(body, tok, cfg, client_id)?;
    let parsed_ns = trace::now_ns();
    prepared.trace_recv_ns = recv_ns;
    prepared.trace_parsed_ns = parsed_ns;
    let generation = run_generation(
        backend,
        tok,
        prepared.as_chat(),
        client_id,
        "/v1/completions",
    )?;
    Ok((prepared, generation))
}

impl PreparedCompletion {
    pub(crate) fn as_chat(&self) -> PreparedChat {
        PreparedChat {
            request: self.request.clone(),
            prompt_tokens: self.prompt_tokens,
            effort: String::from("off"),
            thinking_open: false,
            stream: self.stream,
            include_usage: self.include_usage,
            text_stops: self.text_stops.clone(),
            tools_present: false,
            tools: Vec::new(),
            model: self.model.clone(),
            max_new_tokens: self.request.max_new_tokens,
            trace_recv_ns: self.trace_recv_ns,
            trace_parsed_ns: self.trace_parsed_ns,
            trace_tool_round: 0,
            trace_assistant_turns: 0,
            images: Vec::new(),
        }
    }
}

/// Zählt die Prompt-Token einer Anthropic-Request ohne Generierung.
pub fn count_anthropic_tokens(
    body: &Value,
    tok: &QwenTokenizer,
    cfg: &ServerConfig,
) -> Result<usize, ApiError> {
    let prepared = parse_anthropic_messages(body, tok, cfg, 0, true)?;
    Ok(prepared.prompt_tokens)
}

// Logprobs are rejected by build_sampling until the protocol can return them.
pub const SAMPLING_EXTRAS_DOC: &str = "temperature/top_p/top_k/min_p/penalties/seed/candidate_cap";

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn effort_resolution_defaults_off_and_honours_thinking_flag() {
        assert_eq!(resolve_effort(&json!({}), false), "off");
        assert_eq!(
            resolve_effort(&json!({"enable_thinking": true}), false),
            "high"
        );
        assert_eq!(
            resolve_effort(
                &json!({"enable_thinking": true, "reasoning_effort":"low"}),
                false
            ),
            "low"
        );
        assert_eq!(
            resolve_effort(
                &json!({"thinking":{"type":"enabled","budget_tokens":1024}}),
                true
            ),
            "high"
        );
        assert_eq!(resolve_effort(&json!({"temperature":0.7}), true), "off");
        for (name, level) in [("minimal", "off"), ("low", "low"), ("medium", "medium"), ("max", "xhigh")] {
            assert_eq!(resolve_effort(&json!({"reasoning_effort": name}), false), level);
        }
    }

    #[test]
    fn sampling_defaults_come_from_the_model_card() {
        let get = |body: Value, nano: bool| { let p = build_sampling(&body, nano).unwrap(); (p.temperature, p.top_p, p.top_k, p.min_p) };
        for body in [json!({}), json!({"temperature": null, "top_p": null, "top_k": null, "min_p": null})] {
            assert_eq!(get(body.clone(), false), (1.0, 0.95, 20, 0.0));
            assert_eq!(get(body, true), (1.0, 1.0, 0, 0.005));
        }
        // Was der Client schickt, gilt. Nur der Rest kommt von der Karte.
        assert_eq!(get(json!({"temperature": 0.7, "top_k": 0}), false), (0.7, 0.95, 0, 0.0));
        assert_eq!(get(json!({"top_p": 0.8, "min_p": 0.0}), true), (1.0, 0.8, 0, 0.0));
        for nano in [false, true] { assert_eq!(get(json!({"temperature": 0}), nano), (0.0, 1.0, 0, 0.0)); }
        let p = build_sampling(&json!({}), false).unwrap();
        assert_eq!((p.presence_penalty, p.frequency_penalty, p.repetition_penalty), (0.0, 0.0, 1.0));
    }

    /// Ohne Angabe Mistrals Vorgabe high; abgeschaltetes Denken wird zur kleinsten Stufe, die es gibt.
    #[test]
    #[ignore = "braucht die Modelldatei"]
    fn nano_requests() {
        let tok = QwenTokenizer::from_gguf(std::path::Path::new("/path/to/models/mistral-5-nano/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf")).unwrap();
        let cfg = ServerConfig { vision: None, model: "nano".into(), api_key: None, context_limit: 4096, default_max_tokens: 64 };
        let level = |extra: Value, anthropic: bool| {
            let mut body = json!({"max_tokens": 9, "messages": [{"role": "user", "content": "Hi"}]});
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let p = if anthropic { parse_anthropic_messages(&body, &tok, &cfg, 1, false) } else { parse_openai_chat(&body, &tok, &cfg, 1) }.unwrap();
            assert_eq!(p.request.stop.eos_tokens, [2]);
            let text = tok.decode(&p.request.tokens);
            assert!(text.starts_with("<s>[MODEL_SETTINGS]") && text.ends_with("[INST]Hi[/INST]"), "{text}");
            text.split('"').nth(3).unwrap().to_string()
        };
        for (body, want) in [(json!({}), "high"), (json!({"reasoning_effort": "low"}), "low"), (json!({"reasoning_effort": "medium"}), "high"), (json!({"reasoning_effort": "max"}), "max"),
            (json!({"reasoning_effort": "none"}), "low"), (json!({"enable_thinking": false}), "low"), (json!({"chat_template_kwargs": {"reasoning_effort": "max"}}), "max")] {
            assert_eq!(level(body, false), want);
        }
        for (body, want) in [(json!({}), "high"), (json!({"thinking": {"type": "disabled"}}), "low"), (json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}), "high")] {
            assert_eq!(level(body, true), want);
        }
        assert_eq!(raw_prompt(&tok, "<s>")[0], 1);
        assert!(raw_prompt(&tok, "<s>")[1..].iter().all(|&i| i >= 1000));
    }
}
