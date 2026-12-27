//! Mistral 5 Nano: Token-IDs gegen Mistrals eigenes `mistral_common` (tests/fixtures/nano_oracle.py) auf Mistrals `tekken.json`.
//! `IKARUS_NANO_REF` nennt eine andere Datei `{"texts": [...], "ids": [[...]]}`, etwa einen großen Korpus.
use ikarus_server::tokenizer::QwenTokenizer;
use serde_json::Value;
use std::path::Path;

const GGUF: &str = "/path/to/models/mistral-5-nano/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf";

#[test]
#[ignore = "braucht die Modelldatei"]
fn nano_ids_equal_mistral_common() {
    let tok = QwenTokenizer::from_gguf(Path::new(&std::env::var("IKARUS_NANO_GGUF").unwrap_or(GGUF.into()))).unwrap();
    assert!(tok.nano() && !tok.flash_next());
    assert_eq!((tok.vocab_size(), tok.eos_token_id(), tok.im_start_id(), tok.im_end_id()), (262_144, 2, u32::MAX, u32::MAX));
    let path = std::env::var("IKARUS_NANO_REF").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/nano_texts.json").into());
    let v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let (texts, ids) = (v["texts"].as_array().unwrap(), v["ids"].as_array().unwrap());
    assert_eq!(texts.len(), ids.len());
    let (mut bad, mut count) = (0, 0);
    for (t, want) in texts.iter().zip(ids) {
        let text = t.as_str().unwrap();
        let want: Vec<u32> = want.as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect();
        let got = tok.encode(text, false);
        count += want.len();
        if got != want {
            bad += 1;
            let at = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            if bad <= 10 { eprintln!("{:?}\n  bei {at}: hier {:?} soll {:?}", text.chars().take(80).collect::<String>(), &got[at..got.len().min(at + 6)], &want[at..want.len().min(at + 6)]); }
        }
        assert_eq!(tok.decode(&got), text);
    }
    eprintln!("{} Texte, {count} Token, {bad} abweichend", texts.len());
    assert_eq!(bad, 0);
}
