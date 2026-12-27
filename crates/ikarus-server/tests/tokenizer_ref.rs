//! Vergleichstest gegen die Python-Referenz (`strata_tokenizer.py`).
//!
//! Der Test läuft nur, wenn `IKARUS_QWEN_TOKENIZER_DIR` gesetzt ist; ohne
//! externe Daten ist er ein No-op, damit `cargo test` überall durchläuft.
//! Optional:
//!   IKARUS_QWEN_PYTHON        Python mit `regex` (Default: venv unten)
//!   IKARUS_QWEN_ORACLE_TOOLS  Verzeichnis mit strata_tokenizer.py
//!   IKARUS_TOKENIZER_COMPARE_OUT  Pfad für die Vergleichsausgabe

use ikarus_server::tokenizer::QwenTokenizer;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

const DEFAULT_PYTHON: &str = "python3";
const DEFAULT_TOOLS: &str = "/path/to/tokenizer-ref-tools";

const PY_ORACLE: &str = r#"
import sys
sys.path.insert(0, sys.argv[1])
import strata_tokenizer
tok = strata_tokenizer.Tokenizer.from_dir(sys.argv[2])
for line in sys.stdin:
    line = line.rstrip('\n')
    s = bytes.fromhex(line).decode('utf-8')
    for special in (False, True):
        sys.stdout.write(' '.join(map(str, tok.encode(s, parse_special=special))))
        sys.stdout.write('\n')
"#;

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

fn parse_ids(line: &str) -> Vec<u32> {
    line.split_whitespace()
        .map(|s| s.parse::<u32>().expect("ID der Referenz"))
        .collect()
}

fn oracle_encode(
    python: &Path,
    tools: &Path,
    dir: &Path,
    texts: &[String],
) -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut child = Command::new(python)
        .arg("-c")
        .arg(PY_ORACLE)
        .arg(tools)
        .arg(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap_or_else(|e| panic!("Python-Referenz {} nicht startbar: {e}", python.display()));
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for text in texts {
            writeln!(stdin, "{}", hex_encode(text.as_bytes())).expect("Eingabe an Referenz");
        }
    }
    let output = child.wait_with_output().expect("Referenz beenden");
    assert!(
        output.status.success(),
        "Python-Referenz endete mit {:?}",
        output.status
    );
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 der Referenz");
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines.len(),
        texts.len() * 2,
        "Referenz lieferte {} Zeilen für {} Texte",
        lines.len(),
        texts.len()
    );
    let mut out = Vec::with_capacity(texts.len());
    for i in 0..texts.len() {
        out.push((parse_ids(lines[2 * i]), parse_ids(lines[2 * i + 1])));
    }
    out
}

fn first_diff(want: &[u32], got: &[u32]) -> Option<usize> {
    let n = want.len().min(got.len());
    for i in 0..n {
        if want[i] != got[i] {
            return Some(i);
        }
    }
    if want.len() != got.len() {
        Some(n)
    } else {
        None
    }
}

fn curated_texts() -> Vec<(&'static str, String)> {
    let mut texts: Vec<(&'static str, String)> = vec![
        (
            "deutsch",
            "Der schnelle braune Fuchs springt über den faulen Hund. Größe, Straße, Übung, Äpfel, Öl, „Zitat“ – ja! Größe≠Grösse, Müller & Söhne, müde Bären, Öffnungszeiten.".to_string(),
        ),
        (
            "englisch",
            "The quick brown fox jumps over the lazy dog. It's 2026 and we've already seen don't/can't/they'll, she'd, I'm, you're — plus naïve café.".to_string(),
        ),
        (
            "code",
            "fn main() {\n    let x: Vec<u32> = (0..10).map(|i| i * 2).collect();\n    println!(\"{x:?}\");\n    // comment with 'quotes' and \"escapes\"\n}\n".to_string(),
        ),
        (
            "mathematik",
            "E = mc^2; ∫_0^1 x^2 dx = 1/3; α + β = γ, ∑_{n=1}^{∞} 1/n² = π²/6, x ∈ ℝ, √2 ≈ 1.41421356.".to_string(),
        ),
        (
            "japanisch-aozora",
            "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。国境の長いトンネルを抜けると雪国であった。夜の底が白くなった。信号所に汽車が止まった。あめつちのなかにもわれは……".to_string(),
        ),
        (
            "emoji",
            "😀😃😄😁😆😅🤣😂🙂🙃😉😊😇🥰😍🤩😘😗😚😙🥲😋😛😜🤪😝🤑🤗🤭🤫🤔🤐🤨😐😑😶😏😒🙄😬🤥😌😔😪🤤😴😷🤒🤕🤢🤮🤧🥵🥶🥴😵🤯🤠🥳🥸😎🤓🧐😕😟🙁☹️😮😯😲😳🥺😦😧😨😰😱😖😣😞😓😩😫🥱😤😡😠🤬😈👿💀☠️💩🤡👹👺👻👽👾🤖😺😸😹😻😼😽🙀😿😾🙈🙉🙊".to_string(),
        ),
        (
            "leerzeichen-newlines",
            "line1  \n\n\nline2\t\ttabbed   trailing  \r\n\r\n  leading\n   mixed \n  indented\n\n".to_string(),
        ),
        (
            "kontraktionen",
            "I'm I'M I've I'VE I'll I'LL I'd I'D he's HE'S she'll SHE'LL we're WE'RE they've THEY'VE don't DON'T 's 't 're 've 'm 'll 'd 'L 'lll".to_string(),
        ),
        (
            "ziffern",
            "012345678901234567890 1234567890 3.141592653589793 2,718.281828 ١٢٣ ４５６ १२३ ① Ⅻ".to_string(),
        ),
        (
            "sonderzeichen",
            "!@#$%^&*()_+-=[]{}|;:'\",.<>/?\\`~ © ® ™ € £ ¥ § ¶ † ‡ • … — – «» „“” ‚‘’".to_string(),
        ),
        (
            "spezialmarker",
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHallo<|im_end|>\n<|im_start|>assistant\n<think>Überlegung</think>\n<tool_call>{\"name\":\"x\"}</tool_call>".to_string(),
        ),
        (
            "kombinierende-zeichen",
            "a\u{0345}b a\u{05B0}b e\u{0301} é n\u{0303} ñ \u{0301}x \u{200D}👩‍👩‍👧‍👦".to_string(),
        ),
        (
            "cjk-mixed",
            "日本語のテキスト、中文文本，한국어 텍스트。ひらがな・カタカナ・漢字。ＡＢＣ１２３ ｱｲｳｴｵ".to_string(),
        ),
        (
            "whitespace-grenzfaelle",
            "   x  ! !?  \n\n  y\t\tz \r \n \r\n end  ".to_string(),
        ),
        (
            "json-toolcode",
            "{\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Zürich\\\"}\"}}]}".to_string(),
        ),
        (
            "c0-und-unicode-space",
            "\u{0000}\u{0001}\u{0007}\u{0008}\u{000b}\u{000c}\u{001c}\u{001f}\u{007f}\u{0085}\u{00a0}\u{2003}\u{3000}".to_string(),
        ),
        (
            "emoji-zwj",
            "👨‍👩‍👧‍👦 👍🏽 🇩🇪 1️⃣ 🏳️‍🌈".to_string(),
        ),
        (
            "zahlen-punkte",
            "1,234.56 3e-12 0xDEADBEEF #fff 100% 1/2 2026-12-19 12:34:56".to_string(),
        ),
        (
            "urls-emails",
            "https://example.com/path?q=1&b=2#frag user@example.com ftp://x.y/z".to_string(),
        ),
        (
            "zitate-diakritika",
            "«Ça va?» — “Füße” • naïve café résumé Ångström façade coöperate".to_string(),
        ),
        (
            "unicode-space",
            "\u{00A0}\u{2000}\u{2001}\u{2002}\u{2003}\u{2004}\u{2005}\u{2006}\u{2007}\u{2008}\u{2009}\u{200A}\u{2028}\u{2029}\u{202F}\u{205F}\u{3000}".to_string(),
        ),
        (
            "andere-schriften",
            "مرحبا بالعالم ١٢٣ नमस्ते दुनिया १२३ שלום עולם 123 Θερμότητα".to_string(),
        ),
        (
            "fast-spezial",
            "<|im_star <|im_start <|im_start|> <|im_end|> <|endoftext|> <tool_call>x</tool_call><think>y</think>".to_string(),
        ),
        (
            "kontraktionen-zaehne",
            "a'ReB 'l'l 'L 're 'RE 'lll don't stop, won't you? can't! I'M here.".to_string(),
        ),
        (
            "code-indent",
            "def foo(x):\n\tif x > 0:\n\t\treturn \"a  b\\n\"\n\treturn 'c'\n\n# end".to_string(),
        ),
        (
            "nummern-whitespace",
            "1 12 123 1234 42\t42\r\n42\n\n42   42".to_string(),
        ),
        (
            "satzzeichen-gruppen",
            "a!!!b??c...d---e___f===g///h&&&i|||j:::" .to_string(),
        ),
        (
            "gemischt-de",
            "Die Auftragsdaten (Version 2.1) liegen unter /path/to/ikarus; prüfen: `cargo test --offline -p ikarus-server tokenizer`.".to_string(),
        ),
    ];
    let long = format!(
        "{}\n{}\n{}\n{}\n",
        "Dies ist eine längere Passage mit Umlauten (äöüß), Zahlen 1234567890, englischen Wörtern and some punctuation, plus 日本語 text und Emoji 😀👍🏽. ".repeat(5),
        "fn long_function(value: &str) -> usize { value.chars().filter(|c| c.is_alphanumeric()).count() } // end".repeat(4),
        "  \n\nMehrere    Leerzeichen\tund\n\nZeilenumbrüche  am Ende  \n".repeat(5),
        "a\u{0345}b a\u{05B0}b e\u{0301} 東京 大阪 京都 12345 ¿Qué tal? ¡Hola!".repeat(4),
    );
    texts.push(("lange-passage", long));
    texts
}

fn random_texts(count: usize) -> Vec<String> {
    let alphabet: Vec<char> = "abcXYZ019 .,'\"!?_-()[]{}<>/\\\n\r\t\u{0b}\u{0c}\u{00a0}\u{0345}\u{0301}äöüßé日本語中文한글عربي\u{200d}😀👍🏽"
        .chars()
        .collect();
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let len = 1 + ((state >> 33) as usize % 36);
        let mut s = String::new();
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let idx = ((state >> 32) as usize) % alphabet.len();
            s.push(alphabet[idx]);
        }
        out.push(s);
    }
    out
}

fn diff_summary(want: &[u32], got: &[u32]) -> String {
    match first_diff(want, got) {
        None => "gleich".to_string(),
        Some(i) => format!(
            "erster Unterschied bei Index {i}: ref={:?} rust={:?} (len ref={}, rust={})",
            &want[i..want.len().min(i + 8)],
            &got[i..got.len().min(i + 8)],
            want.len(),
            got.len()
        ),
    }
}

#[test]
fn qwen4_tokenizer_matches_python_reference() {
    let dir = match std::env::var_os("IKARUS_QWEN_TOKENIZER_DIR") {
        Some(v) => PathBuf::from(v),
        None => {
            eprintln!("tokenizer_ref: übersprungen (IKARUS_QWEN_TOKENIZER_DIR nicht gesetzt)");
            return;
        }
    };
    let python = std::env::var_os("IKARUS_QWEN_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_PYTHON));
    let tools = std::env::var_os("IKARUS_QWEN_ORACLE_TOOLS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_TOOLS));

    let t0 = Instant::now();
    let tok = QwenTokenizer::from_dir(&dir).expect("QwenTokenizer laden");
    let load_time = t0.elapsed();

    assert_eq!(tok.vocab_size(), 248_320);
    assert_eq!(tok.eos_token_id(), 248_046);
    assert_eq!(tok.im_start_id(), 248_045);
    assert_eq!(tok.im_end_id(), 248_046);
    assert_eq!(tok.token_id("<|im_start|>"), Some(248_045));
    assert_eq!(tok.token_id("<|im_end|>"), Some(248_046));
    assert_eq!(tok.token_id("definitiv-nicht-im-vokabular"), None);
    assert_eq!(tok.encode("", false), Vec::<u32>::new());
    assert_eq!(tok.encode("", true), Vec::<u32>::new());
    assert!(tok.decode_token_bytes(u32::MAX).is_empty());
    assert!(tok.decode(&[u32::MAX]).is_empty());

    let curated = curated_texts();
    let random = random_texts(160);
    let mut all: Vec<String> = curated.iter().map(|(_, s)| s.clone()).collect();
    all.extend(random.iter().cloned());

    let t1 = Instant::now();
    let reference = oracle_encode(&python, &tools, &dir, &all);
    let oracle_time = t1.elapsed();

    let mut report = String::new();
    let _ = writeln!(
        report,
        "Qwen4-Tokenizer-Vergleich gegen Python-Referenz (strata_tokenizer.py)"
    );
    let _ = writeln!(
        report,
        "Verzeichnis: {}\nPython: {}\nLadezeit Rust: {:.1?}, Referenzlauf: {:.1?}",
        dir.display(),
        python.display(),
        load_time,
        oracle_time
    );
    let _ = writeln!(
        report,
        "Vokabular: {}, eos={}, im_start={}, im_end={}",
        tok.vocab_size(),
        tok.eos_token_id(),
        tok.im_start_id(),
        tok.im_end_id()
    );
    let _ = writeln!(report, "Kuratierte Texte: {}", curated.len());
    let _ = writeln!(report, "Zufallstexte (deterministisch): {}", random.len());

    let mut curated_exact = 0usize;
    let mut curated_roundtrip = 0usize;
    for (i, (name, text)) in curated.iter().enumerate() {
        let (want_plain, want_special) = &reference[i];
        let got_plain = tok.encode(text, false);
        let got_special = tok.encode(text, true);
        let eq_plain = got_plain == *want_plain;
        let eq_special = got_special == *want_special;
        let rt_plain = tok.decode(&got_plain) == *text;
        let rt_special = tok.decode(&got_special) == *text;
        if eq_plain && eq_special {
            curated_exact += 1;
        }
        if rt_plain && rt_special {
            curated_roundtrip += 1;
        }
        let plain_head: Vec<u32> = got_plain.iter().copied().take(12).collect();
        let special_head: Vec<u32> = got_special.iter().copied().take(12).collect();
        let _ = writeln!(
            report,
            "{:02} {:<24} bytes={:4} ids(plain)={:4} ids(special)={:4} ids_plain={} ids_special={} roundtrip={}",
            i + 1,
            name,
            text.len(),
            got_plain.len(),
            got_special.len(),
            if eq_plain { "exakt" } else { "ABWEICHUNG" },
            if eq_special { "exakt" } else { "ABWEICHUNG" },
            if rt_plain && rt_special {
                "exakt"
            } else {
                "ABWEICHUNG"
            },
        );
        if !eq_plain {
            let _ = writeln!(
                report,
                "    plain: {}",
                diff_summary(want_plain, &got_plain)
            );
        }
        if !eq_special {
            let _ = writeln!(
                report,
                "    special: {}",
                diff_summary(want_special, &got_special)
            );
        }
        let _ = writeln!(
            report,
            "    erste IDs plain={:?} special={:?}",
            plain_head, special_head
        );
    }

    let mut random_exact = 0usize;
    let mut random_roundtrip = 0usize;
    for (j, text) in random.iter().enumerate() {
        let (want_plain, want_special) = &reference[curated.len() + j];
        let got_plain = tok.encode(text, false);
        let got_special = tok.encode(text, true);
        let eq_plain = got_plain == *want_plain;
        let eq_special = got_special == *want_special;
        let rt_plain = tok.decode(&got_plain) == *text;
        let rt_special = tok.decode(&got_special) == *text;
        if eq_plain && eq_special {
            random_exact += 1;
        } else if report.matches("ZUFAELLIG ABWEICHUNG").count() < 3 {
            let _ = writeln!(
                report,
                "ZUFAELLIG ABWEICHUNG text={:?} plain={} special={}",
                text,
                diff_summary(want_plain, &got_plain),
                diff_summary(want_special, &got_special)
            );
        }
        if rt_plain && rt_special {
            random_roundtrip += 1;
        }
    }

    // Spezialtoken-Invariante: ohne allow_special keine CONTROL-IDs (248044..=248076),
    // mit allow_special genau die erwarteten Marker-IDs.
    let marker_text = "A<|im_start|>B<|im_end|>C<tool_call>D</tool_call><think>E</think>";
    let plain_ids = tok.encode(marker_text, false);
    assert!(
        plain_ids
            .iter()
            .all(|&id| !(248_044..=248_076).contains(&id)),
        "allow_special=false emittiert ein Spezialtoken: {plain_ids:?}"
    );
    let special_ids = tok.encode(marker_text, true);
    for expected in [248_045u32, 248_046, 248_058, 248_059, 248_068, 248_069] {
        assert!(
            special_ids.contains(&expected),
            "allow_special=true enthält {expected} nicht: {special_ids:?}"
        );
    }
    assert_eq!(tok.decode(&plain_ids), marker_text);
    assert_eq!(tok.decode(&special_ids), marker_text);

    let _ = writeln!(
        report,
        "Kuratierte Texte exakt: {}/{}  Roundtrip decode(encode(s))==s: {}/{}",
        curated_exact,
        curated.len(),
        curated_roundtrip,
        curated.len()
    );
    let _ = writeln!(
        report,
        "Zufallstexte exakt: {}/{}  Roundtrip: {}/{}",
        random_exact,
        random.len(),
        random_roundtrip,
        random.len()
    );
    let _ = writeln!(
        report,
        "Spezialtoken-Invariante: allow_special=false ohne CONTROL-IDs; allow_special=true mit im_start/im_end/tool_call/think: ok"
    );

    print!("{report}");
    if let Some(path) = std::env::var_os("IKARUS_TOKENIZER_COMPARE_OUT") {
        if let Some(parent) = Path::new(&path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(Path::new(&path), &report).expect("Vergleichsausgabe schreiben");
    }

    assert!(
        curated_exact == curated.len(),
        "Abweichung in kuratierten Texten"
    );
    assert!(
        curated_roundtrip == curated.len(),
        "Roundtrip-Abweichung in kuratierten Texten"
    );
    assert!(random_exact == random.len(), "Abweichung in Zufallstexten");
    assert!(
        random_roundtrip == random.len(),
        "Roundtrip-Abweichung in Zufallstexten"
    );
}
