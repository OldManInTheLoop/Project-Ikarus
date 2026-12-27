#!/bin/bash
# AOT only. Compare the reported register mode to the actual static memory sends.
set -euo pipefail
cd "$(dirname "$0")/.."
bash checks/aot.sh
mkdir -p target/audit
cd target/audit
ocloc disasm -file ../kv4/ikv4.bin -dump isa >/dev/null
python3 - <<'PY'
from pathlib import Path
import re
asm=Path('isa/.text.ikv4_pack.asm').read_text()
info=Path('isa/.ze_info').read_text()
assert 'ikv4_pack' in info and 'end of thread' in asm
print("explicit_grf_max",max(map(int,re.findall(r'\br(\d+)\b',asm))))
for key in ['load.ugm','store.ugm','send.gtwy','send.','dpas','scratch','spill']:
    print(key,asm.lower().count(key))
print("scratch_or_spill_fields",[x.strip() for x in info.splitlines() if re.search('scratch|spill|per_thread_memory',x)])
PY
