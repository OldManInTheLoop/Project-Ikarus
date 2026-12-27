//! Aufbereitung für Mistral 5 Nano wie `ImageEncoder` in Mistrals `mistral_common`: durchsichtige Stellen auf Weiß, höchstens
//! 1540 Pixel je Kante, auf Zellen zu 28 Pixeln aufgerundet, bikubisch wie OpenCV auf FP32 (ohne Glättung, ohne Kappen), normiert.
//! Abweichung: Die EXIF-Drehung wird angewandt, das Original liest gedrehte Fotos liegend.
use super::{decode, split};

/// Pixel je Patch und je Token, längste Kante.
const PATCH: usize = 14;
const CELL: usize = 28;
const MAX_EDGE: usize = 1540;
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// `px` [rows*cols][3][14][14], normiert, je 2x2 Patches hintereinander; `rows` und `cols` in Patches.
pub struct Prepared { pub rows: usize, pub cols: usize, pub px: Vec<f32> }

/// Zellen (breit, hoch) für ein Bild. Mehr als `max_tokens` Zellen: Die erlaubte Kante schrumpft zellenweise.
pub fn cells(w: usize, h: usize, max_tokens: usize) -> Result<(usize, usize), String> {
    if w == 0 || h == 0 { return Err("Bild ist leer".into()); }
    for edge in (CELL..=MAX_EDGE).rev().step_by(CELL) {
        let ratio = (h as f64 / edge as f64).max(w as f64 / edge as f64);
        let fit = |v: usize| if ratio > 1.0 { ((v as f64 / ratio).round_ties_even() as usize).max(1) } else { v };
        let (c, r) = (fit(w).div_ceil(CELL), fit(h).div_ceil(CELL));
        if c * r <= max_tokens { return Ok((c, r)); }
    }
    Err(format!("Bild {w} x {h} passt nicht in {max_tokens} Token"))
}

/// Je Zielpunkt vier Quellpunkte mit Gewicht, der Rand wiederholt sich (OpenCV `INTER_CUBIC`, a = -0,75).
fn taps(from: usize, to: usize) -> Vec<[(usize, f32); 4]> {
    const A: f64 = -0.75;
    let near = |x: f64| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    (0..to).map(|t| {
        let f = (t as f64 + 0.5) * (from as f64 / to as f64) - 0.5;
        let (i, x) = (f.floor(), f - f.floor());
        let far = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
        let (b, c) = (near(x), near(1.0 - x));
        let w = [far, b, c, 1.0 - far - b - c];
        std::array::from_fn(|k| (((i as isize + k as isize - 1).max(0) as usize).min(from - 1), w[k] as f32))
    }).collect()
}

fn resize(px: Vec<f32>, (w, h): (usize, usize), (tw, th): (usize, usize)) -> Vec<f32> {
    if (w, h) == (tw, th) { return px; }
    let mut wide = vec![0f32; tw * h * 3];
    let t = taps(w, tw);
    for (o, i) in wide.chunks_exact_mut(tw * 3).zip(px.chunks_exact(w * 3)) {
        for (o, t) in o.as_chunks_mut::<3>().0.iter_mut().zip(&t) { for (c, o) in o.iter_mut().enumerate() { *o = t.iter().map(|(a, k)| i[a * 3 + c] * k).sum(); } }
    }
    let mut out = vec![0f32; tw * th * 3];
    for (o, t) in out.chunks_exact_mut(tw * 3).zip(taps(h, th)) {
        for (a, k) in t { for (o, i) in o.iter_mut().zip(&wide[a * tw * 3..]) { *o += i * k; } }
    }
    out
}

/// Ein Bild als Datei im Speicher, höchstens `max_tokens` Zellen.
pub fn prepare(bytes: &[u8], max_tokens: usize) -> Result<Prepared, String> {
    let i = decode(bytes)?.into_rgba8();
    let (w, h) = (i.width() as usize, i.height() as usize);
    let (c, r) = cells(w, h, max_tokens)?;
    // Auf Weiß legen und runden wie Pillow.
    let px = i.as_raw().as_chunks::<4>().0.iter().flat_map(|p| {
        let a = p[3] as u32;
        [p[0], p[1], p[2]].map(|v| { let t = v as u32 * a + 255 * (255 - a) + 128; (((t >> 8) + t) >> 8) as f32 })
    }).collect();
    let mut px = resize(px, (w, h), (c * CELL, r * CELL));
    for p in px.as_chunks_mut::<3>().0 { for c in 0..3 { p[c] = (p[c] / 255.0 - MEAN[c]) / STD[c]; } }
    let (rows, cols) = (r * 2, c * 2);
    Ok(Prepared { rows, cols, px: split(&px, rows, cols, PATCH) })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes_match_the_original() {
        // Werte aus `ImageEncoder._image_to_num_tokens`, die Kante 1540 und Zellen zu 28.
        for ((w, h), want) in [((1200, 800), (43, 29)), ((400, 400), (15, 15)), ((28, 29), (1, 2)), ((4000, 3000), (55, 42)), ((3000, 2000), (55, 37)), ((9000, 3), (55, 1)), ((1, 1), (1, 1)), ((1541, 1540), (55, 55))] {
            assert_eq!(cells(w, h, 4096).unwrap(), want, "{w}x{h}");
        }
        let (c, r) = cells(4000, 3000, 500).unwrap();
        assert!(c * r <= 500 && c * r > 400);
        assert!(cells(0, 3, 9).is_err());
    }
    #[test]
    fn transparent_is_white_and_constant_stays_constant() {
        for (pixel, want) in [([9, 9, 9, 0], [255.0f32; 3]), ([7, 99, 250, 255], [7.0, 99.0, 250.0])] {
            let mut png = Vec::new();
            image::RgbaImage::from_pixel(50, 31, image::Rgba(pixel)).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
            let p = prepare(&png, 4096).unwrap();
            assert_eq!((p.rows, p.cols, p.px.len()), (4, 4, 16 * 588));
            for (i, v) in p.px.iter().enumerate() { let c = i / 196 % 3; assert!((v - (want[c] / 255.0 - MEAN[c]) / STD[c]).abs() < 1e-5); }
        }
    }
}
