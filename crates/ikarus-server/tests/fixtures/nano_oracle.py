"""Sollwerte für Mistral 5 Nano aus Mistrals eigenem `mistral_common` (Quelltext v1.13.1) und der `tekken.json` aus
mistralai/NemoChonk-Nano-95B-A7B-Preview (SHA-256 27aeaa4a…1bb70c).
Aufruf: python nano_oracle.py tekken.json < anfrage.json > antwort.json
  {"texts": [..]}                          -> "ids"
  {"chats": [{messages, tools, effort}]}   -> je Gespräch zusätzlich "ids" und "text" oder "error"
`reasoning_content` wird zum Denkblock, den Mistral an dieser Stelle erwartet."""
import json, sys
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

tok = MistralTokenizer.from_file(sys.argv[1], mode=ValidationMode.test)
raw = tok.instruct_tokenizer.tokenizer
special = {i: raw.id_to_piece(i) for i in range(1000)}
def show(ids):
    out, run = [], []
    for i in ids + [0]:
        if i < 1000:
            out.append(raw.decode(run)); run = []
            out.append(special[i])
        else: run.append(i)
    return "".join(out[:-1])
def message(m, last):
    m = dict(m); r = m.pop("reasoning_content", None)
    if r: m["content"] = [{"type": "thinking", "thinking": r}] + ([{"type": "text", "text": m["content"]}] if m.get("content") else [])
    if last and m["role"] == "assistant": m["prefix"] = True
    return m
q = json.load(sys.stdin)
if "texts" in q: q["ids"] = [raw.encode(s, bos=False, eos=False) for s in q["texts"]]
for c in q.get("chats", []):
    try:
        kw = {"messages": [message(m, i + 1 == len(c["messages"])) for i, m in enumerate(c["messages"])]}
        if c.get("tools"): kw["tools"] = c["tools"]
        if c.get("effort"): kw["reasoning_effort"] = c["effort"]
        c["ids"] = tok.encode_chat_completion(ChatCompletionRequest(**kw)).tokens
        c["text"] = show(c["ids"])
    except Exception as e: c["error"] = f"{type(e).__name__}: {e}"[:300]
json.dump(q, sys.stdout, ensure_ascii=False)
