"""Read-only B70 load guard for a short, isolated correctness run."""
from pathlib import Path
import datetime, time, subprocess
card, = [p.parent for p in Path('/sys/class/drm').glob('card[0-9]*/device/device')
         if p.is_file() and p.read_text().strip() == '0xe223']
pci=card.resolve().name
nodes={p.name for p in (card/"drm").iterdir()}
gt=card/'tile0/gt0'
def sample():
    info={}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=Path.home().stat().st_uid: continue
            for fd in (proc/'fd').iterdir():
                try:
                    if fd.readlink().name not in nodes: continue
                    data=dict(line.split(':',1) for line in (proc/'fdinfo'/fd.name).read_text().splitlines() if ':' in line)
                    if data.get('drm-pdev','').strip()!=pci: continue
                    info[data['drm-client-id']]=sum(int(v.split()[0]) for k,v in data.items() if k.startswith('drm-cycles-'))
                except (OSError,KeyError): pass
        except OSError: pass
    return info
before=sample()
freq=[]
for _ in range(6):
    freq.append(int((gt/'freq0/act_freq').read_text()))
    time.sleep(.1)
after=sample()
delta=sum(max(v-before.get(k,0),0) for k,v in after.items())
status=(gt/'gtidle/idle_status').read_text().strip()
service=subprocess.run(['systemctl','--user','is-active','xestrata-qwen4.service'],capture_output=True,text=True).stdout.strip()
print(datetime.datetime.now().astimezone().isoformat(),pci,'0xe223',status,'MHz',freq,'DRM clients',len(after),'cycle delta',delta,'xestrata',service,flush=True)
if not after or any(freq) or delta or status!='gt-c6' or service!='inactive':raise SystemExit(1)
