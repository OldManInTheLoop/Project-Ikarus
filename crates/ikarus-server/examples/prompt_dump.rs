//! Diagnose: rendert einen OpenAI-Chat-Request mit der Server-Vorlage und gibt den
//! Prompt-String aus. Für den Paritätsvergleich mit XeStrata/Jinja:
//!   echo '<request-json>' | cargo run -p ikarus-server --example prompt_dump
//! Mit Pfad zu einem GGUF als Argument: Token-IDs, wie der Server sie rechnet.
use ikarus_server::template::{openai_messages, openai_tools, render_chat_prompt, encode_chat_prompt};
use ikarus_server::tokenizer::QwenTokenizer;
use std::io::Read;

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).expect("stdin");
    let body: serde_json::Value = serde_json::from_str(&s).expect("json");
    let msgs = openai_messages(body.get("messages").expect("messages")).expect("messages");
    let tools = match body.get("tools") {
        Some(t) => openai_tools(t).expect("tools"),
        None => Vec::new(),
    };
    let effort = body
        .get("effort")
        .and_then(|v| v.as_str())
        .unwrap_or("off");
    if let Some(p) = std::env::args().nth(1) {
        let tok = QwenTokenizer::from_gguf(std::path::Path::new(&p)).expect("Tokenizer");
        println!("{}", encode_chat_prompt(&tok, effort, &msgs, &tools).iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
        return;
    }
    print!("{}", render_chat_prompt(effort, &msgs, &tools));
}
