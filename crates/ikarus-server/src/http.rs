//! Kleiner HTTP/1.1- und SSE-Server ohne externe HTTP-Abhängigkeit.
//! Routen: OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`,
//! Anthropic `/v1/messages`, `/v1/messages/count_tokens` (Claude Code),
//! sowie `/health`.

use crate::api::{self, ApiError, Generation, ServerConfig};
use crate::backend::BackendHandle;
use crate::tokenizer::QwenTokenizer;
use crate::trace;
use ikarus_scheduler::FinishReason;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_HEADER_BYTES: usize = 256 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 8 * 1024;
const MAX_CONCURRENT_CONNS: usize = 128;
const REQUEST_READ_DEADLINE: Duration = Duration::from_secs(60);

#[derive(Debug)]
struct HttpReadError {
    status: u16,
    message: String,
}

impl HttpReadError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self { status: 400, message: msg.into() }
    }
    fn too_large(msg: impl Into<String>) -> Self {
        Self { status: 413, message: msg.into() }
    }
}

struct ConnGuard(Arc<AtomicUsize>);
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct HttpRequest {
    method: String,
    target: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, HttpReadError> {
    let default_lang = crate::i18n::default_lang();
    let deadline = Instant::now() + REQUEST_READ_DEADLINE;
    let read_more = |stream: &mut TcpStream, tmp: &mut [u8], lang: crate::i18n::Lang| -> Result<usize, HttpReadError> {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err(HttpReadError::bad_request(crate::i18n::http::request_timeout(lang)));
        };
        let _ = stream.set_read_timeout(Some(rem.max(Duration::from_millis(100))));
        stream
            .read(tmp)
            .map_err(|e| HttpReadError::bad_request(crate::i18n::http::read_error(lang, &e)))
    };
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_bytes(&buf, b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(HttpReadError::too_large(crate::i18n::http::header_too_large(default_lang)));
        }
        let n = read_more(stream, &mut tmp, default_lang)?;
        if n == 0 {
            return Err(HttpReadError::bad_request(crate::i18n::http::closed_before_header(default_lang)));
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let first = lines.next().ok_or_else(|| HttpReadError::bad_request(crate::i18n::http::empty_request_line(default_lang)))?;
    let mut parts = first.split_whitespace();
    let method = parts.next().ok_or_else(|| HttpReadError::bad_request(crate::i18n::http::missing_method(default_lang)))?.to_string();
    let target = parts.next().ok_or_else(|| HttpReadError::bad_request(crate::i18n::http::missing_target(default_lang)))?.to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    // Nach dem Parsen der Header steht `Accept-Language` für lokalisierte Fehlermeldungen bereit.
    let lang = headers
        .get("accept-language")
        .and_then(|h| crate::i18n::Lang::from_accept_language(h))
        .unwrap_or(default_lang);
    let mut rest = buf[header_end + 4..].to_vec();
    if headers
        .get("expect")
        .is_some_and(|v| v.to_ascii_lowercase().contains("100-continue"))
    {
        stream
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .map_err(|e| HttpReadError::bad_request(format!("100-continue: {e}")))?;
        let _ = stream.flush();
    }
    let chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let body = if chunked {
        // Chunked-Encoding lesen, bis der Null-Chunk gesehen wurde (Overflow- & OOM-sicher).
        let mut out = Vec::new();
        loop {
            while !rest.windows(2).any(|w| w == b"\r\n") {
                if rest.len() > MAX_CHUNK_LINE_BYTES {
                    return Err(HttpReadError::too_large(crate::i18n::http::chunk_header_too_large(lang)));
                }
                let n = read_more(stream, &mut tmp, lang)?;
                if n == 0 {
                    return Err(HttpReadError::bad_request(crate::i18n::http::chunked_body_incomplete(lang)));
                }
                rest.extend_from_slice(&tmp[..n]);
            }
            let line_end = rest.windows(2).position(|w| w == b"\r\n").unwrap();
            if line_end > MAX_CHUNK_LINE_BYTES {
                return Err(HttpReadError::too_large(crate::i18n::http::chunk_header_too_large(lang)));
            }
            let size_line = String::from_utf8_lossy(&rest[..line_end]).to_string();
            let size = usize::from_str_radix(size_line.split(';').next().unwrap_or("").trim(), 16)
                .map_err(|_| HttpReadError::bad_request(crate::i18n::http::invalid_chunk_size(lang)))?;
            rest.drain(..line_end + 2);
            if size == 0 {
                break;
            }
            let next_len = out
                .len()
                .checked_add(size)
                .ok_or_else(|| HttpReadError::too_large(crate::i18n::http::body_too_large(lang)))?;
            if size > MAX_BODY_BYTES || next_len > MAX_BODY_BYTES {
                return Err(HttpReadError::too_large(crate::i18n::http::body_too_large(lang)));
            }
            let need = size
                .checked_add(2)
                .ok_or_else(|| HttpReadError::too_large(crate::i18n::http::chunk_too_large(lang)))?;
            while rest.len() < need {
                let n = read_more(stream, &mut tmp, lang)?;
                if n == 0 {
                    return Err(HttpReadError::bad_request(crate::i18n::http::chunked_body_incomplete(lang)));
                }
                rest.extend_from_slice(&tmp[..n]);
            }
            if &rest[size..size + 2] != b"\r\n" {
                return Err(HttpReadError::bad_request(crate::i18n::http::missing_chunk_delimiter(lang)));
            }
            out.extend_from_slice(&rest[..size]);
            rest.drain(..need);
        }
        out
    } else {
        let len = match headers.get("content-length") {
            None => 0usize,
            Some(v) => v
                .trim()
                .parse::<usize>()
                .map_err(|_| HttpReadError::bad_request(crate::i18n::http::invalid_content_length(lang)))?,
        };
        if len > MAX_BODY_BYTES {
            return Err(HttpReadError::too_large(crate::i18n::http::body_too_large(lang)));
        }
        while rest.len() < len {
            let n = read_more(stream, &mut tmp, lang)?;
            if n == 0 {
                return Err(HttpReadError::bad_request(crate::i18n::http::body_incomplete(lang)));
            }
            rest.extend_from_slice(&tmp[..n]);
        }
        rest.truncate(len);
        rest
    };
    Ok(HttpRequest {
        method,
        target,
        headers,
        body,
    })
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        499 => "Client Closed Request",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

fn write_json(stream: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
    let text = serde_json::to_string(body).unwrap_or_else(|_| "{}".into());
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n",
        reason_phrase(status),
        text.len()
    );
    head.push_str(&text);
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

fn openai_error_body(message: &str, kind: &str) -> Value {
    json!({"error":{"message":message,"type":kind,"param":null,"code":null}})
}

fn anthropic_error_body(message: &str, kind: &str) -> Value {
    json!({"type":"error","error":{"type":kind,"message":message}})
}

fn send_error_for_path(
    stream: &mut TcpStream,
    status: u16,
    path: &str,
    err: &ApiError,
) -> std::io::Result<()> {
    let body = if path.starts_with("/v1/messages") {
        anthropic_error_body(&err.message, err.kind)
    } else {
        let mut body = openai_error_body(&err.message, err.kind);
        body["error"]["code"] = json!(err.code);
        body
    };
    write_json(stream, status, &body)
}

fn sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
    )?;
    stream.flush()
}

fn sse_raw(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    stream.write_all(data.as_bytes())?;
    stream.flush()
}

fn sse_data(stream: &mut TcpStream, value: &Value) -> std::io::Result<()> {
    let text = serde_json::to_string(value).unwrap_or_else(|_| "{}".into());
    sse_raw(stream, &format!("data: {text}\n\n"))
}

fn sse_event(stream: &mut TcpStream, event: &str, value: &Value) -> std::io::Result<()> {
    let text = serde_json::to_string(value).unwrap_or_else(|_| "{}".into());
    sse_raw(stream, &format!("event: {event}\ndata: {text}\n\n"))
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

static FALLBACK_ID: AtomicU64 = AtomicU64::new(1);

fn new_id(prefix: &str) -> String {
    let n = FALLBACK_ID.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}{:x}{:x}", unix_now(), n)
}

use crate::api::Update;
use crate::incremental::Part;

fn monitor_error(backend: &BackendHandle, client_id: u64, e: &ApiError) {
    if let Some(m) = backend.monitor.get() {
        m.update(client_id, |r| {
            let cancelled = e.kind == "client_disconnect" || e.status == 499;
            r["status"] = json!(if cancelled { "cancelled" } else { "error" });
            r["error"] = json!(crate::monitor::clip(&e.message));
        });
    }
}

fn disconnected(e: std::io::Error) -> ApiError {
    ApiError::new(499, "client_disconnect", e.to_string())
}

/// A closed client (time-out, Ctrl-C) sends the same FIN as a half-closed one, but
/// only the latter still answers probes. The kernel keeps
/// answering for an orphaned socket until net.ipv4.tcp_fin_timeout (60 s by default).
#[cfg(target_os = "linux")]
fn probe_peer(stream: &TcpStream) {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn setsockopt(fd: i32, level: i32, name: i32, value: *const i32, len: u32) -> i32;
    }
    const SOL_SOCKET: i32 = 1;
    const SO_KEEPALIVE: i32 = 9;
    const IPPROTO_TCP: i32 = 6;
    // KEEPINTVL, KEEPCNT and KEEPIDLE first, then enable.
    for (level, name, value) in [
        (IPPROTO_TCP, 5, 2),
        (IPPROTO_TCP, 6, 3),
        (IPPROTO_TCP, 4, 2),
        (SOL_SOCKET, SO_KEEPALIVE, 1),
    ] {
        // SAFETY: `value` is a live i32 and the descriptor belongs to `stream`.
        // Failure only means slower detection.
        unsafe { setsockopt(stream.as_raw_fd(), level, name, &value, 4) };
    }
}
#[cfg(not(target_os = "linux"))]
fn probe_peer(_: &TcpStream) {}

// HTTP/1.1 Connection: close, one request per connection. SSE comments
// probe the write side even during prefill and never add a data event.
fn poll_client(stream: &mut TcpStream, sse: bool) -> Result<(), ApiError> {
    if sse {
        return sse_raw(stream, ": keep-alive\n\n").map_err(disconnected);
    }
    stream.set_nonblocking(true).map_err(disconnected)?;
    let peek = stream.peek(&mut [0u8; 1]);
    stream.set_nonblocking(false).map_err(disconnected)?;
    match peek {
        // FIN can be a legal HTTP half-close. Only a socket error proves
        // disconnection before writing the non-streaming response. After FIN
        // peek keeps returning 0, so read the error left by keep-alive probes.
        Ok(0) => match stream.take_error() {
            Ok(None) => Ok(()),
            Ok(Some(e)) | Err(e) => Err(disconnected(e)),
        },
        Err(e)
            if e.kind() != std::io::ErrorKind::WouldBlock
                && e.kind() != std::io::ErrorKind::Interrupted =>
        {
            Err(disconnected(e))
        }
        _ => Ok(()),
    }
}

#[derive(Default)]
struct Blocks {
    index: usize,
    active: Option<Part>,
}
impl Blocks {
    fn close(&mut self, s: &mut TcpStream) -> Result<(), ApiError> {
        if self.active.take().is_some() {
            sse_event(
                s,
                "content_block_stop",
                &json!({"type":"content_block_stop","index":self.index}),
            )
            .map_err(disconnected)?;
            self.index += 1;
        }
        Ok(())
    }
    fn write(&mut self, s: &mut TcpStream, part: Part, text: &str) -> Result<(), ApiError> {
        if self.active != Some(part) {
            self.close(s)?;
            let block = match part {
                Part::Reasoning => json!({"type":"thinking","thinking":""}),
                Part::Text => json!({"type":"text","text":""}),
            };
            sse_event(
                s,
                "content_block_start",
                &json!({"type":"content_block_start","index":self.index,"content_block":block}),
            )
            .map_err(disconnected)?;
            self.active = Some(part);
        }
        if !text.is_empty() {
            let delta = match part {
                Part::Reasoning => json!({"type":"thinking_delta","thinking":text}),
                Part::Text => json!({"type":"text_delta","text":text}),
            };
            sse_event(
                s,
                "content_block_delta",
                &json!({"type":"content_block_delta","index":self.index,"delta":delta}),
            )
            .map_err(disconnected)?;
        }
        Ok(())
    }
}

pub(crate) fn openai_finish_reason(g: &Generation) -> &'static str {
    if g.stop_sequence.is_some() {
        return "stop";
    }
    if g.parsed.has_tool_calls() {
        "tool_calls"
    } else {
        match g.finish {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

fn anthropic_stop_reason(g: &Generation) -> &'static str {
    if g.stop_sequence.is_some() {
        return "stop_sequence";
    }
    if g.parsed.has_tool_calls() {
        "tool_use"
    } else {
        match g.finish {
            FinishReason::Stop => "end_turn",
            FinishReason::Length => "max_tokens",
        }
    }
}

fn openai_usage(g: &Generation) -> Value {
    let p = g.usage.prompt_tokens;
    let c = g.usage.generated_tokens;
    let cached = g.usage.cached_prompt_tokens;
    json!({
        "prompt_tokens": p,
        "completion_tokens": c,
        "total_tokens": p + c,
        "prompt_tokens_details": {"cached_tokens": cached}
    })
}

pub(crate) fn openai_tool_calls(g: &Generation) -> Vec<Value> {
    let mut out = Vec::new();
    for call in &g.parsed.tool_calls {
        let id = call.id.clone().unwrap_or_else(|| new_id("call_"));
        out.push(json!({
            "id": id,
            "type": "function",
            "function": {"name": call.name, "arguments": call.arguments_json()}
        }));
    }
    out
}

// Server-side successful writes, on the same clock as the request trace.
// No timestamp is synthesized for empty content or an unsuccessful write.
struct FlushTrace {
    enabled: bool,
    client: u64,
    recv: u64,
    role: Option<u64>,
    reasoning: Option<u64>,
    text: Option<u64>,
    tool: Option<u64>,
}
impl FlushTrace {
    fn new(client: u64, recv: u64) -> Self {
        Self {
            enabled: trace::enabled(),
            client,
            recv,
            role: None,
            reasoning: None,
            text: None,
            tool: None,
        }
    }
    fn delta(&mut self, part: Part, text: &str) {
        if self.enabled && !text.is_empty() {
            let slot = match part {
                Part::Text => &mut self.text,
                Part::Reasoning => &mut self.reasoning,
            };
            slot.get_or_insert_with(trace::now_ns);
        }
    }
    fn json(&mut self, g: &Generation, chat: bool) {
        if self.enabled {
            let t = trace::now_ns();
            self.text = (!g.parsed.content.is_empty()).then_some(t);
            self.tool = (chat && g.parsed.has_tool_calls()).then_some(t);
            self.reasoning = (chat && !g.parsed.reasoning.is_empty()).then_some(t);
        }
    }
}
impl Drop for FlushTrace {
    fn drop(&mut self) {
        if self.enabled {
            let visible = self.text.into_iter().chain(self.tool).min();
            trace::emit(
                json!({"event":"http_flush","http_request":self.client,"recv_ns":self.recv,
                "role_ns":self.role,"reasoning_ns":self.reasoning,"text_ns":self.text,"tool_ns":self.tool,
                "visible_ns":visible,"visible_ttft_ns":visible.map(|v|v.saturating_sub(self.recv))}),
            );
        }
    }
}

pub fn handle_openai_chat(
    stream: &mut TcpStream,
    backend: &BackendHandle,
    tok: &QwenTokenizer,
    cfg: &ServerConfig,
    client_id: u64,
    body: &Value,
    recv_ns: u64,
) -> Result<(), ApiError> {
    let mut prepared = api::parse_openai_chat(body, tok, cfg, client_id)?;
    let mut flush = FlushTrace::new(client_id, recv_ns);
    prepared.trace_recv_ns = recv_ns;
    prepared.trace_parsed_ns = trace::now_ns();
    let stream_mode = prepared.stream;
    let include_usage = prepared.include_usage;
    let model = prepared.model.clone();
    let id = new_id("chatcmpl-");
    let created = unix_now();

    if stream_mode {
        sse_headers(stream).map_err(disconnected)?;
        let initial = json!({
            "id": id, "object":"chat.completion.chunk", "created": created, "model": model,
            "choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]
        });
        sse_data(stream, &initial).map_err(disconnected)?;
        if flush.enabled {
            flush.role = Some(trace::now_ns());
        }
        let generation = match api::generate_with(
            backend,
            tok,
            prepared,
            client_id,
            "/v1/chat/completions",
            |update| {
                let Update::Delta(part, text) = update else {
                    return poll_client(stream, true);
                };
                let delta = match part {
                    Part::Reasoning => json!({"reasoning_content":text}),
                    Part::Text => json!({"content":text}),
                };
                sse_data(stream,&json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,
                "choices":[{"index":0,"delta":delta,"finish_reason":null}]})).map_err(disconnected)?;
                flush.delta(part, text);
                Ok(())
            },
        ) {
            Ok(g) => g,
            Err(e) => {
                monitor_error(backend, client_id, &e);
                let _ = sse_data(
                    stream,
                    &json!({"error":{"message":e.message,"type":e.kind}}),
                );
                let _ = sse_raw(stream, "data: [DONE]\n\n");
                return Ok(());
            }
        };
        let tool_calls = openai_tool_calls(&generation);
        for (i, tc) in tool_calls.iter().enumerate() {
            let delta = json!({"id": id, "object":"chat.completion.chunk", "created": created, "model": model,
                "choices":[{"index":0,"delta":{"tool_calls":[{"index":i,"id":tc["id"],"type":"function","function":tc["function"]}]},"finish_reason":null}]});
            sse_data(stream, &delta).map_err(disconnected)?;
            if flush.enabled {
                flush.tool.get_or_insert_with(trace::now_ns);
            }
        }
        let finish = openai_finish_reason(&generation);
        let final_chunk = json!({"id": id, "object":"chat.completion.chunk", "created": created, "model": model,
            "choices":[{"index":0,"delta":{},"finish_reason":finish}]});
        sse_data(stream, &final_chunk).map_err(disconnected)?;
        if include_usage {
            let usage_chunk = json!({"id": id, "object":"chat.completion.chunk", "created": created, "model": model,
                "choices":[], "usage": openai_usage(&generation)});
            sse_data(stream, &usage_chunk).map_err(disconnected)?;
        }
        sse_raw(stream, "data: [DONE]\n\n").map_err(disconnected)?;
        return Ok(());
    }

    let generation = api::generate_with(
        backend,
        tok,
        prepared,
        client_id,
        "/v1/chat/completions",
        |_| poll_client(stream, false),
    )?;
    let tool_calls = openai_tool_calls(&generation);
    let mut message = json!({"role":"assistant"});
    if !generation.parsed.content.is_empty() || tool_calls.is_empty() {
        message["content"] = Value::String(generation.parsed.content.clone());
    } else {
        message["content"] = Value::Null;
    }
    if !tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(tool_calls);
    }
    if !generation.parsed.reasoning.is_empty() {
        message["reasoning_content"] = Value::String(generation.parsed.reasoning.clone());
    }
    let response = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": openai_finish_reason(&generation)}],
        "usage": openai_usage(&generation)
    });
    write_json(stream, 200, &response).map_err(|e| ApiError::internal(format!("Antwort: {e}")))?;
    flush.json(&generation, true);
    Ok(())
}

pub fn handle_openai_completion(
    stream: &mut TcpStream,
    backend: &BackendHandle,
    tok: &QwenTokenizer,
    cfg: &ServerConfig,
    client_id: u64,
    body: &Value,
    recv_ns: u64,
) -> Result<(), ApiError> {
    let mut prepared = api::parse_openai_completion(body, tok, cfg, client_id)?;
    let mut flush = FlushTrace::new(client_id, recv_ns);
    prepared.trace_recv_ns = recv_ns;
    prepared.trace_parsed_ns = trace::now_ns();
    let id = new_id("cmpl-");
    let created = unix_now();
    let model = prepared.model.clone();
    if prepared.stream {
        sse_headers(stream).map_err(disconnected)?;
    }
    let generation = match api::generate_with(
        backend,
        tok,
        prepared.as_chat(),
        client_id,
        "/v1/completions",
        |update| match update {
            Update::Poll => poll_client(stream, prepared.stream),
            Update::Delta(Part::Reasoning, _) => Ok(()),
            Update::Delta(Part::Text, text) => {
                sse_data(
                    stream,
                    &json!({"id":id,"object":"text_completion","created":created,"model":model,
                "choices":[{"text":text,"index":0,"logprobs":null,"finish_reason":null}]}),
                )
                .map_err(disconnected)?;
                flush.delta(Part::Text, text);
                Ok(())
            }
        },
    ) {
        Ok(g) => g,
        Err(e) if prepared.stream => {
            monitor_error(backend, client_id, &e);
            let _ = sse_data(stream, &openai_error_body(&e.message, e.kind));
            let _ = sse_raw(stream, "data: [DONE]\n\n");
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    if prepared.stream {
        let reason = openai_finish_reason(&generation);
        let v = json!({"id": id, "object":"text_completion", "created": created, "model": model,
            "choices":[{"text":"","index":0,"logprobs":null,"finish_reason":reason}]});
        sse_data(stream, &v).map_err(disconnected)?;
        if prepared.include_usage {
            sse_data(
                stream,
                &json!({"id": id, "object":"text_completion", "created": created, "model": model,
                "choices":[], "usage": openai_usage(&generation)}),
            )
            .map_err(disconnected)?;
        }
        sse_raw(stream, "data: [DONE]\n\n").map_err(disconnected)?;
        return Ok(());
    }
    let response = json!({
        "id": id, "object":"text_completion", "created": created, "model": model,
        "choices":[{"text":generation.parsed.content,"index":0,"logprobs":null,"finish_reason":openai_finish_reason(&generation)}],
        "usage": openai_usage(&generation)
    });
    write_json(stream, 200, &response).map_err(|e| ApiError::internal(format!("Antwort: {e}")))?;
    flush.json(&generation, false);
    Ok(())
}

/// Unlike OpenAI, `input_tokens` excludes the cached part.
fn anthropic_usage(g: &Generation) -> Value {
    let u = &g.usage;
    json!({
        "input_tokens": u.prompt_tokens.saturating_sub(u.cached_prompt_tokens),
        "output_tokens": u.generated_tokens,
        "cache_read_input_tokens": u.cached_prompt_tokens
    })
}

fn anthropic_content_blocks(g: &Generation) -> Vec<Value> {
    let mut blocks = Vec::new();
    if !g.parsed.reasoning.is_empty() {
        blocks.push(json!({"type":"thinking","thinking":g.parsed.reasoning,"signature":""}));
    }
    if !g.parsed.content.is_empty() || g.parsed.tool_calls.is_empty() {
        blocks.push(json!({"type":"text","text":g.parsed.content}));
    }
    for call in &g.parsed.tool_calls {
        let id = call.id.clone().unwrap_or_else(|| new_id("toolu_"));
        blocks.push(json!({"type":"tool_use","id":id,"name":call.name,"input":call.arguments}));
    }
    blocks
}

pub fn handle_anthropic_messages(
    stream: &mut TcpStream,
    backend: &BackendHandle,
    tok: &QwenTokenizer,
    cfg: &ServerConfig,
    client_id: u64,
    body: &Value,
    recv_ns: u64,
) -> Result<(), ApiError> {
    let mut prepared = api::parse_anthropic_messages(body, tok, cfg, client_id, false)?;
    let mut flush = FlushTrace::new(client_id, recv_ns);
    prepared.trace_recv_ns = recv_ns;
    prepared.trace_parsed_ns = trace::now_ns();
    let stream_mode = prepared.stream;
    let model = prepared.model.clone();
    let prompt_tokens = prepared.prompt_tokens;
    let id = new_id("msg_");

    if stream_mode {
        sse_headers(stream).map_err(disconnected)?;
        let start = json!({
            "type":"message_start",
            "message":{
                "id":id, "type":"message", "role":"assistant", "model":model,
                "content":[], "stop_reason":null, "stop_sequence":null,
                "usage":{"input_tokens":prompt_tokens,"output_tokens":0}
            }
        });
        sse_event(stream, "message_start", &start).map_err(disconnected)?;
        if flush.enabled {
            flush.role = Some(trace::now_ns());
        }
        let mut blocks = Blocks::default();
        let generation = match api::generate_with(
            backend,
            tok,
            prepared,
            client_id,
            "/v1/messages",
            |update| match update {
                Update::Poll => poll_client(stream, true),
                Update::Delta(part, text) => {
                    blocks.write(stream, part, text)?;
                    flush.delta(part, text);
                    Ok(())
                }
            },
        ) {
            Ok(g) => g,
            Err(e) => {
                monitor_error(backend, client_id, &e);
                let _ = sse_event(
                    stream,
                    "error",
                    &json!({"type":"error","error":{"type":e.kind,"message":e.message}}),
                );
                return Ok(());
            }
        };
        if generation.parsed.content.is_empty() && generation.parsed.tool_calls.is_empty() {
            blocks.write(stream, Part::Text, "")?;
        }
        blocks.close(stream)?;
        for (index, call) in (blocks.index..).zip(&generation.parsed.tool_calls) {
            let call_id = call.id.clone().unwrap_or_else(|| new_id("toolu_"));
            sse_event(stream, "content_block_start", &json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":call_id,"name":call.name,"input":{}}}))
                .map_err(disconnected)?;
            if flush.enabled {
                flush.tool.get_or_insert_with(trace::now_ns);
            }
            sse_event(stream, "content_block_delta", &json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":call.arguments_json()}}))
                .map_err(disconnected)?;
            sse_event(
                stream,
                "content_block_stop",
                &json!({"type":"content_block_stop","index":index}),
            )
            .map_err(disconnected)?;
        }
        let stop_reason = anthropic_stop_reason(&generation);
        sse_event(stream, "message_delta", &json!({"type":"message_delta","delta":{"stop_reason":stop_reason,"stop_sequence":generation.stop_sequence},"usage":anthropic_usage(&generation)}))
            .map_err(disconnected)?;
        sse_event(stream, "message_stop", &json!({"type":"message_stop"})).map_err(disconnected)?;
        return Ok(());
    }

    let generation = api::generate_with(backend, tok, prepared, client_id, "/v1/messages", |_| {
        poll_client(stream, false)
    })?;
    let response = json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": anthropic_content_blocks(&generation),
        "stop_reason": anthropic_stop_reason(&generation),
        "stop_sequence": generation.stop_sequence,
        "usage": anthropic_usage(&generation)
    });
    write_json(stream, 200, &response).map_err(|e| ApiError::internal(format!("Antwort: {e}")))?;
    flush.json(&generation, true);
    Ok(())
}

fn check_auth(req: &HttpRequest, cfg: &ServerConfig) -> bool {
    let Some(expected) = &cfg.api_key else {
        return true;
    };
    if req
        .headers
        .get("x-api-key")
        .is_some_and(|key| key == expected)
    {
        return true;
    }
    if req
        .headers
        .get("authorization")
        .and_then(|auth| auth.strip_prefix("Bearer "))
        .is_some_and(|rest| rest == expected)
    {
        return true;
    }
    false
}

fn normalize_path(target: &str) -> String {
    let path = target.split('?').next().unwrap_or(target);
    let p = path.trim_end_matches('/');
    if p.is_empty() || p == "/" {
        "/".into()
    } else if p.starts_with("/v1/") || p == "/v1" || p == "/health" {
        p.to_string()
    } else if p.starts_with('/') {
        format!("/v1{p}")
    } else {
        format!("/v1/{p}")
    }
}

const STALL_LIMIT: Duration = Duration::from_secs(60);

fn handle_connection(
    mut stream: TcpStream,
    backend: Arc<BackendHandle>,
    tok: Arc<QwenTokenizer>,
    cfg: Arc<ServerConfig>,
    client_seq: Arc<AtomicU64>,
) {
    let recv_ns = trace::now_ns();
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));
    let _ = stream.set_nodelay(true);
    probe_peer(&stream);
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(e) => {
            let body = openai_error_body(&e.message, "invalid_request_error");
            let _ = write_json(&mut stream, e.status, &body);
            return;
        }
    };
    let path = normalize_path(&req.target);
    if req.method == "OPTIONS" {
        let _ = stream.write_all(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n");
        let _ = stream.flush();
        return;
    }
    if req.method == "GET" && path == "/health" {
        let (status, label) = match backend.is_alive() {
            false => (503, "faulted"),
            // No healthy step takes this long; the device or driver hangs.
            true if backend.step_age() > STALL_LIMIT => (503, "stalled"),
            true => (200, "ok"),
        };
        let body = json!({"status":label,"model":cfg.model,"slots":backend.slots(),"context":backend.context(),"chunk":backend.chunk()});
        let _ = write_json(&mut stream, status, &body);
        return;
    }
    // Sprache pro HTTP-Anfrage aus `Accept-Language` (Fallback: Server-Standardsprache).
    let req_lang = req
        .headers
        .get("accept-language")
        .and_then(|h| crate::i18n::Lang::from_accept_language(h))
        .unwrap_or_else(crate::i18n::default_lang);
    if !check_auth(&req, &cfg) {
        let err = ApiError::new(
            401,
            "authentication_error",
            crate::i18n::http::invalid_api_key(req_lang),
        );
        let _ = send_error_for_path(&mut stream, 401, &path, &err);
        return;
    }
    if req.method == "GET" {
        if let Some(m) = backend.monitor.get() {
            let page = match path.as_str() {
                "/" | "/v1" | "/v1/monitor" | "/v1/index.html" => Some((
                    "text/html; charset=utf-8",
                    include_bytes!("monitor.html").as_slice(),
                )),
                "/v1/favicon.png" | "/v1/favicon.ico" => {
                    Some(("image/png", include_bytes!("favicon.png").as_slice()))
                }
                _ => None,
            };
            if page.is_some() || matches!(path.as_str(), "/v1/api/monitor" | "/v1/metrics") {
                let Some(addr) = stream.local_addr().ok() else {
                    return;
                };
                let host = req.headers.get("host").map(String::as_str).unwrap_or("");
                let local = addr.ip().is_loopback()
                    && ["localhost", "127.0.0.1", "[::1]"]
                        .iter()
                        .any(|h| host == *h || host == format!("{h}:{}", addr.port()));
                if !local
                    || req
                        .headers
                        .get("sec-fetch-site")
                        .is_some_and(|s| s == "cross-site")
                {
                    let _ = stream.write_all(
                        b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                    return;
                }
                let snap;
                let (mime, bytes) = if let Some(page) = page {
                    page
                } else {
                    snap = m.snapshot(&backend, path == "/v1/metrics");
                    ("application/json; charset=utf-8", snap.as_bytes())
                };
                let _=write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nConnection: close\r\n\r\n",bytes.len()).and_then(|_|stream.write_all(bytes));
                return;
            }
        }
        match path.as_str() {
            "/v1/models" => {
                let body = json!({"object":"list","data":[{"id":cfg.model,"object":"model","created":unix_now(),"owned_by":"ikarus"}]});
                let _ = write_json(&mut stream, 200, &body);
            }
            "/health" => {
                let body = json!({"status":"ok","model":cfg.model,"slots":backend.slots(),"context":backend.context(),"chunk":backend.chunk()});
                let _ = write_json(&mut stream, 200, &body);
            }
            _ => {
                let err = ApiError::new(404, "not_found_error", crate::i18n::http::unknown_route(req_lang));
                let _ = send_error_for_path(&mut stream, 404, &path, &err);
            }
        }
        return;
    }
    if req.method != "POST" {
        let err = ApiError::new(405, "invalid_request_error", crate::i18n::http::method_not_allowed(req_lang));
        let _ = send_error_for_path(&mut stream, 405, &path, &err);
        return;
    }
    let body: Value = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(e) => {
            let err = ApiError::bad_request(crate::i18n::http::invalid_json(req_lang, &e));
            let _ = send_error_for_path(&mut stream, 400, &path, &err);
            return;
        }
    };
    let client_id = client_seq.fetch_add(1, Ordering::Relaxed) + 1;
    let monitor = backend.monitor.get().filter(|_| {
        matches!(
            path.as_str(),
            "/v1/chat/completions" | "/v1/completions" | "/v1/messages"
        )
    });
    if let Some(m) = monitor {
        m.begin(client_id, &path, &cfg.model, &req.body);
    }
    let result = match path.as_str() {
        "/v1/chat/completions" => {
            handle_openai_chat(&mut stream, &backend, &tok, &cfg, client_id, &body, recv_ns)
        }
        "/v1/completions" => {
            handle_openai_completion(&mut stream, &backend, &tok, &cfg, client_id, &body, recv_ns)
        }
        "/v1/messages" => {
            handle_anthropic_messages(&mut stream, &backend, &tok, &cfg, client_id, &body, recv_ns)
        }
        "/v1/messages/count_tokens" => match api::count_anthropic_tokens(&body, &tok, &cfg) {
            Ok(n) => write_json(&mut stream, 200, &json!({"input_tokens": n}))
                .map_err(|e| ApiError::internal(format!("Antwort: {e}"))),
            Err(e) => Err(e),
        },
        _ => Err(ApiError::new(404, "not_found_error", crate::i18n::http::unknown_route(req_lang))),
    };
    if let Err(e) = result {
        monitor_error(&backend, client_id, &e);
        if e.kind == "client_disconnect" {
            return;
        }
        // Wenn bereits SSE-Header geschrieben wurden, ist dieser Fehler
        // bestmöglich schon im Stream gemeldet; ein zweiter HTTP-Header wäre
        // ungültig. Wir versuchen ihn nur dann, wenn noch nichts geschrieben
        // wurde — für die meisten Fehler (Parsing/Validierung) ist das der Fall.
        let _ = send_error_for_path(&mut stream, e.status, &path, &e);
    }
}

/// Wakes as soon as a connection is pending. The timeout only bounds how late a
/// shutdown request is noticed; it never delays a client.
#[cfg(unix)]
fn wait_readable(listener: &TcpListener, timeout_ms: i32) {
    use std::os::fd::AsRawFd;
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    unsafe extern "C" {
        fn poll(fds: *mut PollFd, count: std::ffi::c_ulong, timeout: i32) -> i32;
    }
    const POLLIN: i16 = 1;
    let mut fd = PollFd { fd: listener.as_raw_fd(), events: POLLIN, revents: 0 };
    // SAFETY: one valid, exclusively borrowed entry; the listener outlives the call.
    if unsafe { poll(&mut fd, 1, timeout_ms) } < 0 {
        std::thread::sleep(Duration::from_millis(5));
    }
}
#[cfg(not(unix))]
fn wait_readable(_: &TcpListener, _: i32) {
    std::thread::sleep(Duration::from_millis(5));
}

/// Startet den HTTP-Server auf einem bereits gebundenen Listener und liefert
/// die tatsächliche Adresse (nützlich für Port 0 in Tests) sowie den Join-Handle.
pub fn start_server(
    listener: TcpListener,
    backend: BackendHandle,
    tok: Arc<QwenTokenizer>,
    cfg: ServerConfig,
) -> Result<(SocketAddr, JoinHandle<()>), String> {
    start_server_with_shutdown(listener, backend, tok, cfg, Arc::new(AtomicBool::new(false)))
}

/// Startet den HTTP-Server mit sauberem Shutdown-Signal: sobald `shutdown` auf `true`
/// gesetzt wird, nimmt der Listener keine neuen Verbindungen mehr an und wartet bis zu
/// 10 Sekunden auf laufende HTTP-Requests, bevor `BackendHandle` sauber gedroppt wird.
pub fn start_server_with_shutdown(
    listener: TcpListener,
    backend: BackendHandle,
    tok: Arc<QwenTokenizer>,
    cfg: ServerConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<(SocketAddr, JoinHandle<()>), String> {
    let addr = listener
        .local_addr()
        .map_err(|e| format!("Listener-Adresse: {e}"))?;
    if backend.monitor.get().is_some() && !addr.ip().is_loopback() {
        return Err("Monitor requires loopback".into());
    }
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("Listener nonblocking: {e}"))?;
    let backend = Arc::new(backend);
    let cfg = Arc::new(cfg);
    let client_seq = Arc::new(AtomicU64::new(0));
    let active_conns = Arc::new(AtomicUsize::new(0));
    let handle = std::thread::Builder::new()
        .name("ikarus-http".into())
        .spawn(move || {
            while !shutdown.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let prev = active_conns.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_CONCURRENT_CONNS {
                            active_conns.fetch_sub(1, Ordering::AcqRel);
                            let body = openai_error_body(
                                crate::i18n::http::server_overloaded(crate::i18n::default_lang()),
                                "server_error",
                            );
                            let _ = write_json(&mut stream, 503, &body);
                            continue;
                        }
                        let guard = ConnGuard(Arc::clone(&active_conns));
                        let backend = Arc::clone(&backend);
                        let tok = Arc::clone(&tok);
                        let cfg = Arc::clone(&cfg);
                        let seq = Arc::clone(&client_seq);
                        if std::thread::Builder::new()
                            .name("ikarus-http-conn".into())
                            .spawn(move || {
                                let _guard = guard;
                                handle_connection(stream, backend, tok, cfg, seq);
                            })
                            .is_err()
                        {
                            // guard drops here and decrements active_conns
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        wait_readable(&listener, 100);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        eprintln!("HTTP accept-Fehler: {e}");
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            }
            // Graceful Drain: laufende HTTP-Anfragen bis zu 10 s auslaufen lassen.
            let drain_deadline = Instant::now() + Duration::from_secs(10);
            while active_conns.load(Ordering::Acquire) > 0 && Instant::now() < drain_deadline {
                std::thread::sleep(Duration::from_millis(50));
            }
            // Cancel the rest between two steps. The process must not exit while the
            // worker is inside a device submission.
            backend.begin_shutdown();
            // Der Worker legt dann noch bis zu 40 s lang Gespräche auf die SSD. Eine offene Verbindung darf das nicht
            // abschneiden. Zusammen höchstens 55 s, systemd wartet 60.
            let cancelled = Instant::now();
            while backend.is_alive() && cancelled.elapsed() < Duration::from_secs(45)
                || active_conns.load(Ordering::Acquire) > 0 && cancelled.elapsed() < Duration::from_secs(5)
            {
                std::thread::sleep(Duration::from_millis(20));
            }
        })
        .map_err(|e| format!("HTTP-Thread: {e}"))?;
    Ok((addr, handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_openai_and_anthropic_paths() {
        assert_eq!(normalize_path("/v1/messages"), "/v1/messages");
        assert_eq!(normalize_path("/messages?beta=true"), "/v1/messages");
        assert_eq!(normalize_path("/chat/completions/"), "/v1/chat/completions");
        assert_eq!(normalize_path("/health"), "/health");
    }

    #[test]
    fn error_bodies_match_protocol() {
        let o = openai_error_body("x", "invalid_request_error");
        assert_eq!(o["error"]["message"], "x");
        let a = anthropic_error_body("x", "invalid_request_error");
        assert_eq!(a["type"], "error");
        assert_eq!(a["error"]["message"], "x");
        assert_eq!(reason_phrase(503), "Service Unavailable");
    }

    #[test]
    fn chunked_overflow_and_malformed_content_length_rejected_without_panic() {
        use std::net::TcpListener;
        let send = |raw: &[u8]| -> Result<HttpRequest, HttpReadError> {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = l.local_addr().unwrap();
            let payload = raw.to_vec();
            let j = std::thread::spawn(move || {
                let mut c = TcpStream::connect(addr).unwrap();
                let _ = c.write_all(&payload);
                let _ = c.shutdown(std::net::Shutdown::Write);
            });
            let (mut s, _) = l.accept().unwrap();
            let r = read_http_request(&mut s);
            let _ = j.join();
            r
        };

        // 1. Chunked size overflow (ehemals Panic bei size + 2!)
        let e = send(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\n").err().unwrap();
        assert_eq!(e.status, 413);

        // 2. Ungültige Content-Length -> 400 statt stilles 0
        let e = send(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: abc\r\n\r\n").err().unwrap();
        assert_eq!(e.status, 400);

        // 3. Zu große Content-Length -> 413
        let e = send(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999999\r\n\r\n").err().unwrap();
        assert_eq!(e.status, 413);

        // 4. Korrektes Chunked-Encoding funktioniert weiterhin
        let ok = send(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n").unwrap();
        assert_eq!(ok.body, b"hello");
    }
}
