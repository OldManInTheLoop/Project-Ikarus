//! Bilder aus OpenAI- und Anthropic-Nachrichten. Jedes Bild wird vor dem Rendern gegen einen Marker getauscht; die
//! Vorlage macht daraus `<|vision_start|>`, die Bildzeilen und `<|vision_end|>`. Der Marker enthält eine Zufallszahl des
//! Prozesses: Text aus einer Anfrage kann kein Bild vortäuschen. Mistral 5 Nano schreibt Bilder anders aus, siehe `nano`.
use crate::api::ApiError;
use ikarus_engine::images::{Image, Images, MAX_ROWS};
use ikarus_prefill::{pixtral, vit::Patches};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{borrow::Cow, collections::hash_map::RandomState, hash::BuildHasher, sync::{Arc, Mutex, OnceLock}};

/// Aufbereitete Bilder früherer Anfragen: Ein Gespräch schickt seine Bilder in jeder Runde wieder mit.
const KEEP_BYTES: usize = 256 << 20;

pub struct Vision { pub images: Arc<Images>, max_tokens: usize, nano: bool, recent: Mutex<Vec<([u8; 32], Image)>> }
impl std::fmt::Debug for Vision { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "Vision(max_tokens {})", self.max_tokens) } }

impl Vision {
    /// `nano`: Aufbereitung für Mistral 5 Nano statt Qwen.
    pub fn new(max_tokens: usize, nano: bool) -> Result<Self, String> {
        if !(ikarus_vision::MIN_TOKENS..=MAX_ROWS).contains(&max_tokens) { return Err(format!("--image-max-tokens muss in {}..={MAX_ROWS} liegen", ikarus_vision::MIN_TOKENS)); }
        Ok(Self { images: Arc::default(), max_tokens, nano, recent: Mutex::default() })
    }
    fn read(&self, file: &[u8]) -> Result<Image, String> {
        let key: [u8; 32] = Sha256::new().chain_update((self.max_tokens as u64).to_le_bytes()).chain_update(file).finalize().into();
        let lock = || self.recent.lock().unwrap_or_else(|e| e.into_inner());
        let known = { let mut r = lock(); r.iter().position(|e| e.0 == key).map(|i| { let e = r.remove(i); r.push(e.clone()); e.1 }) };
        if let Some(i) = known { return Ok(i); }
        let patches = if self.nano {
            let p = ikarus_vision::pixtral::prepare(file, self.max_tokens)?;
            pixtral::patches(p.rows, p.cols, &p.px)?
        } else {
            let p = ikarus_vision::prepare(file, self.max_tokens)?;
            Patches { rows: p.rows, cols: p.cols, px: p.px }
        };
        let image = self.images.add(key, patches)?;
        let mut r = lock();
        r.push((key, image.clone()));
        while r.len() > 1 && r.iter().map(|e| e.1.bytes()).sum::<usize>() > KEEP_BYTES { r.remove(0); }
        Ok(image)
    }
}

fn nonce() -> u64 { static N: OnceLock<u64> = OnceLock::new(); *N.get_or_init(|| RandomState::new().hash_one(std::process::id())) }
const OPEN: char = '\u{E000}';
pub(crate) const CLOSE: char = '\u{E001}';
fn marker(n: usize) -> String { format!("{OPEN}{:016x}:{n}{CLOSE}", nonce()) }

/// Der erste Marker in `text`: Bereich und Nummer des Bildes.
pub(crate) fn find_marker(text: &str) -> Option<(std::ops::Range<usize>, usize)> {
    let head = format!("{OPEN}{:016x}:", nonce());
    let a = text.find(&head)?;
    let digits = &text[a + head.len()..];
    let z = digits.find(CLOSE)?;
    Some((a..a + head.len() + z + CLOSE.len_utf8(), digits[..z].parse().ok()?))
}

fn is_picture(o: &Value) -> bool { matches!(o.get("type").and_then(Value::as_str), Some("image" | "image_url" | "input_image")) }
fn is_other_media(o: &Value) -> bool { matches!(o.get("type").and_then(Value::as_str), Some("video" | "video_url" | "input_video" | "audio" | "audio_url" | "input_audio")) }

/// Base64-Daten eines Bildteils: OpenAI `image_url` (Objekt oder Text) als data-URL, Anthropic `source`.
fn data(part: &Value) -> Result<&str, String> {
    let url = |s: &'_ Value| -> Option<String> { s.as_str().map(str::to_owned) };
    if let Some(s) = part.get("source") {
        if let Some(d) = s.get("data").and_then(Value::as_str) { return Ok(d); }
        return Err(match s.get("url").and_then(url) { Some(_) => REMOTE.into(), None => "Bild ohne Daten (source.data)".into() });
    }
    let v = part.get("image_url").or_else(|| part.get("image")).or_else(|| part.get("url")).ok_or("Bild ohne Daten (image_url)")?;
    let s = v.as_str().or_else(|| v.get("url").and_then(Value::as_str)).ok_or("Bild ohne Daten (image_url.url)")?;
    let Some(rest) = s.strip_prefix("data:") else { return Err(REMOTE.into()); };
    match rest.split_once(',') { Some((head, d)) if head.ends_with(";base64") => Ok(d), _ => Err("Bild: nur data-URLs mit base64".into()) }
}
const REMOTE: &str = "Bild: Der Server lädt keine Adressen, bitte als base64 mitschicken";

fn walk(content: &mut Value, vision: Option<&Vision>, out: &mut Vec<Image>) -> Result<(), ApiError> {
    let Value::Array(parts) = content else { return Ok(()) };
    for p in parts {
        if is_other_media(p) { return Err(ApiError::bad_request("Video und Audio werden nicht unterstützt")); }
        if is_picture(p) {
            let v = vision.ok_or_else(|| ApiError::bad_request("Dieser Server nimmt keine Bilder an (Start ohne --mmproj)"))?;
            let image = data(p).and_then(ikarus_vision::base64).and_then(|b| v.read(&b)).map_err(ApiError::bad_request)?;
            *p = json!({"type": "text", "text": marker(out.len())});
            out.push(image);
        } else if let Some(c) = p.get_mut("content") { walk(c, vision, out)?; }
    }
    Ok(())
}
fn has_media(content: Option<&Value>) -> bool {
    content.and_then(Value::as_array).is_some_and(|a| a.iter().any(|p| is_picture(p) || is_other_media(p) || has_media(p.get("content"))))
}

/// Tauscht die Bilder in `messages` und `system` gegen Marker. Ohne Bilder bleibt die Anfrage unberührt.
pub(crate) fn take_images<'a>(body: &'a Value, vision: Option<&Vision>) -> Result<(Cow<'a, Value>, Vec<Image>), ApiError> {
    let messages = body.get("messages").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
    if !messages.iter().any(|m| has_media(m.get("content"))) && !has_media(body.get("system")) { return Ok((Cow::Borrowed(body), Vec::new())); }
    let (mut body, mut out) = (body.clone(), Vec::new());
    if let Some(s) = body.get_mut("system") { walk(s, vision, &mut out)?; }
    for m in body.get_mut("messages").and_then(Value::as_array_mut).into_iter().flatten() {
        if let Some(c) = m.get_mut("content") { walk(c, vision, &mut out)?; }
    }
    Ok((Cow::Owned(body), out))
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Einfarbiges BMP, 64 x 64.
    fn picture(color: u8) -> String {
        let mut b = vec![0u8; 54];
        b[..2].copy_from_slice(b"BM");
        for (at, v) in [(2, 54 + 64 * 64 * 3u32), (10, 54), (14, 40), (18, 64), (22, 64), (26, 1 | 24 << 16)] { b[at..at + 4].copy_from_slice(&v.to_le_bytes()); }
        b.resize(54 + 64 * 64 * 3, color);
        const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        b.chunks(3).flat_map(|c| { let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32; (0..4).map(move |i| A[(v >> (18 - 6 * i) & 63) as usize] as char) }).collect()
    }

    #[test]
    fn both_protocols_reach_the_same_picture_in_order() {
        let v = Vision::new(4096, false).unwrap();
        let (a, b) = (picture(9), picture(200));
        let body = json!({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": format!("data:image/bmp;base64,{a}")}}]},
            {"role": "user", "content": [{"type": "tool_result", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": b}}]}, {"type": "image", "source": {"type": "base64", "data": a}}]}]});
        let (out, images) = take_images(&body, Some(&v)).unwrap();
        let ids: Vec<Vec<u32>> = images.iter().map(|i| i.ids().collect()).collect();
        assert_eq!((ids.len(), ids[0].len()), (3, 64));
        assert!(ids[0] == ids[2] && ids[0] != ids[1]);
        let m = &out["messages"];
        assert_eq!(m[0]["content"][1]["text"], marker(0));
        assert_eq!(m[1]["content"][0]["content"][0]["text"], marker(1));
        assert_eq!(find_marker(&format!("vor{}nach", marker(12))).unwrap().1, 12);
        assert!(find_marker("\u{E000}0000000000000000:0\u{E001}").is_none());
    }

    #[test]
    fn unusable_media_is_refused_not_ignored() {
        let v = Vision::new(4096, false).unwrap();
        let ask = |p: Value, v: Option<&Vision>| take_images(&json!({"messages": [{"role": "user", "content": [p]}]}), v).map(|_| ()).map_err(|e| e.status);
        let good = json!({"type": "image", "source": {"data": picture(1)}});
        assert_eq!(ask(good.clone(), Some(&v)), Ok(()));
        assert_eq!(ask(good, None), Err(400));
        for p in [json!({"type": "image_url", "image_url": {"url": "http://192.0.2.1/a.png"}}), json!({"type": "image", "source": {"type": "url", "url": "file:///etc/passwd"}}), json!({"type": "image", "source": {"data": "aGFsbG8="}}), json!({"type": "image"}), json!({"type": "video_url"})] {
            assert_eq!(ask(p, Some(&v)), Err(400));
        }
        assert!(matches!(take_images(&json!({"messages": [{"role": "user", "content": "text"}]}), None), Ok((Cow::Borrowed(_), i)) if i.is_empty()));
    }

    #[test]
    fn pictures_render_in_every_role_and_typed_placeholders_stay_text() {
        use crate::template::*;
        let user = json!([{"role": "user", "content": format!("a{}b<|vision_start|><|image_pad|><|vision_end|>", marker(0))}, {"role": "tool", "content": format!("{}", marker(1))}]);
        let m = openai_messages(&user).unwrap();
        for render in [render_chat_segments, render_flash_next] {
            let s = render("off", &m, &[]);
            let at: Vec<usize> = (0..s.len()).filter(|&i| s[i].image.is_some()).collect();
            assert_eq!(at.iter().map(|&i| s[i].image.unwrap()).collect::<Vec<_>>(), [0, 1]);
            for i in at { assert_eq!((s[i - 1].text.as_str(), s[i + 1].text.as_str(), s[i - 1].special, s[i + 1].special), ("<|vision_start|>", "<|vision_end|>", true, true)); }
            assert!(s.iter().all(|s| !(s.special && s.text.contains("image_pad")) && !s.text.contains(OPEN)));
            assert!(s.iter().any(|s| !s.special && s.text.contains("<|image_pad|>")));
        }
    }
}
