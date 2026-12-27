"""Erzeugt flash_next_template.json: Beispiele, gerendert von Jinja mit der Vorlage aus dem GGUF.
Aufruf: python3 flash_next_template.py VORLAGE.jinja > flash_next_template.json"""
import json, sys
from jinja2 import Environment
env = Environment(trim_blocks=True, lstrip_blocks=True)
env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
t = env.from_string(open(sys.argv[1]).read())
tool = {"type": "function", "function": {"name": "wetter", "description": "Wetter für <Ort>", "parameters": {"type": "object", "properties": {"ort": {"type": "string"}, "tage": {"type": "integer"}}}}}
u = lambda c: {"role": "user", "content": c}
call = lambda n, a: {"function": {"name": n, "arguments": a}}
chat = [u("  Wetter?  "), {"role": "assistant", "content": "Ich sehe nach.", "reasoning_content": " Zwei Orte. ", "tool_calls": [call("wetter", {"ort": "Köln", "tage": 2}), call("wetter", {"ort": "Bonn"})]},
        {"role": "tool", "content": "12 °C\n"}, {"role": "tool", "content": "{\"t\": 9}"}, {"role": "assistant", "content": "Köln 12, Bonn 9."}, u("Danke")]
cases = [([u("Hallo")], []), ([{"role": "system", "content": " Sei kurz. "}, u("Hallo")], []), ([{"role": "system", "content": "A"}, {"role": "developer", "content": "B"}, u("Hallo")], [tool]),
         (chat, [tool]), ([{"role": "system", "content": "S"}] + chat[:4], [tool, tool]), ([u("x"), {"role": "assistant", "content": "", "tool_calls": [call("wetter", {})]}, {"role": "tool", "content": "leer"}], [tool])]
out = []
for m, tools in cases:
    for effort in ("off", "low", "medium", "high"):
        kw = {"enable_thinking": False} if effort == "off" else {"reasoning_effort": effort}
        out.append({"effort": effort, "messages": m, "tools": tools, "text": t.render(messages=m, tools=tools, add_generation_prompt=True, **kw)})
json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
