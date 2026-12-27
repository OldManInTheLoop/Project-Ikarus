//! Bilder lesen und aufbereiten wie `Qwen2VLImageProcessorFast` (transformers): EXIF-Drehung, RGB, auf Vielfache von
//! 32 Pixeln verzerrt (bikubisch wie Pillow), dann in 16er-Patches zerlegt, je 2x2 Patches hintereinander.
//! Mistral 5 Nano hat eine eigene Aufbereitung, siehe `pixtral`.
#![forbid(unsafe_code)]
pub mod pixtral;
use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
use std::io::Cursor;

/// Pixel je Token und Kante: 2x2 Patches zu 16.
const CELL: usize = 32;
const PATCH: usize = 16;
/// Untergrenze der Token je Bild (`shortest_edge`: 65 536 Pixel).
pub const MIN_TOKENS: usize = 64;
/// Größte Kante und größter Speicher beim Dekodieren.
const MAX_EDGE: u32 = 16384;
const MAX_ALLOC: u64 = 512 << 20;

/// `px` [rows*cols][3][16][16], `rows` und `cols` in Patches.
pub struct Prepared { pub rows: usize, pub cols: usize, pub px: Vec<u8> }

/// Zielmaße (Breite, Höhe) in Pixeln: `smart_resize` des Originals.
pub fn target(w: usize, h: usize, max_tokens: usize) -> Result<(usize, usize), String> {
    if w == 0 || h == 0 { return Err("Bild ist leer".into()); }
    if w.max(h) > 200 * w.min(h) { return Err(format!("Seitenverhältnis {w} x {h} über 200")); }
    let (fw, fh, c) = (w as f64, h as f64, CELL as f64);
    let (min, max) = ((MIN_TOKENS * CELL * CELL) as f64, (max_tokens * CELL * CELL) as f64);
    // Python rundet halbe Werte zur geraden Zahl.
    let (tw, th) = ((fw / c).round_ties_even() * c, (fh / c).round_ties_even() * c);
    let (tw, th) = if tw * th > max {
        let b = (fw * fh / max).sqrt();
        (((fw / b / c).floor() * c).max(c), ((fh / b / c).floor() * c).max(c))
    } else if tw * th < min {
        let b = (min / (fw * fh)).sqrt();
        ((fw * b / c).ceil() * c, (fh * b / c).ceil() * c)
    } else { (tw, th) };
    // Sehr schmale Bilder: Die kurze Kante bleibt bei einer Zelle, die lange kann dann zu groß sein.
    if tw * th > max { return Err(format!("Bild {w} x {h} passt nicht in {max_tokens} Token")); }
    Ok((tw as usize, th as usize))
}

fn decode(bytes: &[u8]) -> Result<DynamicImage, String> {
    let err = |e: image::ImageError| format!("Bild nicht lesbar: {e}");
    let mut r = ImageReader::new(Cursor::new(bytes)).with_guessed_format().map_err(|e| format!("Bild nicht lesbar: {e}"))?;
    if r.format().is_none() { return Err("Bildformat nicht erkannt (unterstützt: PNG, JPEG, WebP, BMP)".into()); }
    let mut limits = Limits::default();
    (limits.max_image_width, limits.max_image_height, limits.max_alloc) = (Some(MAX_EDGE), Some(MAX_EDGE), Some(MAX_ALLOC));
    r.limits(limits);
    let mut d = r.into_decoder().map_err(err)?;
    let turn = d.orientation().map_err(err)?;
    let mut i = DynamicImage::from_decoder(d).map_err(err)?;
    i.apply_orientation(turn);
    Ok(i)
}

/// Gewichte einer Achse: je Zielpunkt (erster Quellpunkt, Festkommagewichte mit 22 Bit), wie Pillow `precompute_coeffs`.
fn taps(from: usize, to: usize) -> Vec<(usize, Vec<i64>)> {
    let cubic = |x: f64| { let x = x.abs(); if x < 1.0 { (1.5 * x - 2.5) * x * x + 1.0 } else if x < 2.0 { ((x - 5.0) * x + 8.0) * x * -0.5 + 2.0 } else { 0.0 } };
    let scale = from as f64 / to as f64;
    let wide = scale.max(1.0);
    (0..to).map(|t| {
        let mid = (t as f64 + 0.5) * scale;
        let a = ((mid - 2.0 * wide + 0.5) as isize).max(0) as usize;
        let b = ((mid + 2.0 * wide + 0.5) as usize).min(from);
        let w: Vec<f64> = (a..b).map(|x| cubic((x as f64 - mid + 0.5) / wide)).collect();
        let sum: f64 = w.iter().sum();
        (a, w.iter().map(|w| (w / sum * (1 << 22) as f64).round() as i64).collect())
    }).collect()
}
fn clip(v: i64) -> u8 { ((v + (1 << 21)) >> 22).clamp(0, 255) as u8 }

fn resize(px: Vec<u8>, (w, h): (usize, usize), (tw, th): (usize, usize)) -> Vec<u8> {
    let wide = if w == tw { px } else {
        let t = taps(w, tw);
        let mut out = vec![0; tw * h * 3];
        for (o, i) in out.chunks_exact_mut(tw * 3).zip(px.chunks_exact(w * 3)) {
            for (o, (a, k)) in o.as_chunks_mut::<3>().0.iter_mut().zip(&t) {
                let mut s = [0i64; 3];
                for (p, k) in i[a * 3..].as_chunks::<3>().0.iter().zip(k) { for c in 0..3 { s[c] += p[c] as i64 * k; } }
                *o = s.map(clip);
            }
        }
        out
    };
    if h == th { return wide; }
    let row = tw * 3;
    let mut out = vec![0; row * th];
    let mut s = vec![0i64; row];
    for (o, (a, k)) in out.chunks_exact_mut(row).zip(taps(h, th)) {
        s.fill(0);
        for (i, k) in wide[a * row..].chunks_exact(row).zip(k) { for (s, &p) in s.iter_mut().zip(i) { *s += p as i64 * k; } }
        for (o, &s) in o.iter_mut().zip(&s) { *o = clip(s); }
    }
    out
}

/// Ein Bild als Datei im Speicher, höchstens `max_tokens` Token.
pub fn prepare(bytes: &[u8], max_tokens: usize) -> Result<Prepared, String> {
    let i = decode(bytes)?.into_rgb8();
    let (w, h, px) = (i.width() as usize, i.height() as usize, i.into_raw());
    let (tw, th) = target(w, h, max_tokens)?;
    let px = resize(px, (w, h), (tw, th));
    let (rows, cols) = (th / PATCH, tw / PATCH);
    Ok(Prepared { rows, cols, px: split(&px, rows, cols, PATCH) })
}

/// Zeilenweise RGB-Pixel nach [rows*cols][3][edge][edge], je 2x2 Patches hintereinander.
fn split<T: Copy>(px: &[T], rows: usize, cols: usize, edge: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(px.len());
    for t in 0..rows * cols {
        let (g, i) = (t / 4, t % 4);
        let (r, c) = (g / (cols / 2) * 2 + i / 2, g % (cols / 2) * 2 + i % 2);
        for color in 0..3 { for y in 0..edge { for x in 0..edge { out.push(px[((r * edge + y) * cols * edge + c * edge + x) * 3 + color]); } } }
    }
    out
}

/// Base64 nach RFC 4648, auch die URL-Fassung; Leerraum und Füllzeichen zählen nicht.
pub fn base64(text: &str) -> Result<Vec<u8>, String> {
    let (mut out, mut acc, mut bits) = (Vec::with_capacity(text.len() / 4 * 3), 0u32, 0);
    for b in text.bytes().filter(|b| !b.is_ascii_whitespace() && *b != b'=') {
        let v = match b { b'A'..=b'Z' => b - b'A', b'a'..=b'z' => b - b'a' + 26, b'0'..=b'9' => b - b'0' + 52, b'+' | b'-' => 62, b'/' | b'_' => 63, _ => return Err("Bilddaten sind kein Base64".into()) };
        (acc, bits) = (acc << 6 | v as u32, bits + 6);
        if bits >= 8 { bits -= 8; out.push((acc >> bits) as u8); }
    }
    if bits == 6 { return Err("Bilddaten sind abgeschnitten".into()); }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes_match_the_original() {
        // Werte aus transformers `smart_resize(h, w, 32, 65536, max)`.
        for ((w, h), max, want) in [((640, 480), 4096, (640, 480)), ((400, 400), 4096, (384, 384)), ((10, 10), 4096, (256, 256)), ((4000, 3000), 1024, (1152, 864)), ((80, 1000), 4096, (96, 928)), ((1920, 1080), 4096, (1920, 1088))] {
            assert_eq!(target(w, h, max).unwrap(), want, "{w}x{h}");
        }
        assert!(target(1, 300, 4096).is_err() && target(0, 3, 4096).is_err());
        for w in (1..3000).step_by(37) { for h in (1..3000).step_by(41) {
            if let Ok((a, b)) = target(w, h, 1024) { assert!(a % 32 == 0 && b % 32 == 0 && a * b <= 1024 * 1024 && a * b >= 65536, "{w}x{h}: {a}x{b}"); }
        } }
    }
    #[test]
    fn base64_forms() {
        for (t, b) in [("aGFsbG8=", &b"hallo"[..]), ("aGFs\nbG8", b"hallo"), ("-_8", &[0xfb, 0xff]), ("", b"")] { assert_eq!(base64(t).unwrap(), b); }
        assert!(base64("a").is_err() && base64("ab*c").is_err());
    }
    #[test]
    fn constant_images_stay_constant_and_junk_is_refused() {
        let mut png = Vec::new();
        image::RgbImage::from_pixel(300, 217, image::Rgb([7, 99, 250])).write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let p = prepare(&png, 4096).unwrap();
        assert_eq!((p.rows, p.cols), (14, 20));
        for (i, v) in p.px.iter().enumerate() { assert_eq!(*v, [7, 99, 250][i / 256 % 3]); }
        for junk in [&b""[..], b"GIF89a", b"hallo", &png[..60]] { assert!(prepare(junk, 4096).is_err()); }
    }
}
