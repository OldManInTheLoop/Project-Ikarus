"""Build a temporary instrumented B70 bench. Does not start any device."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
target = root.parents[1] / 'target' / 'prefill-audit'
target.mkdir(exist_ok=True, parents=True)


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def scope(src, name, tag, extra=''):
    start = src.index('fn ' + name + '(')
    at = src.index('{', start) + 1
    return src[:at] + f'\nlet _timer=audit::span("{tag}");\n' + extra + src[at:]


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    for folder in ['src', 'checks', 'kernels']:
        shutil.copytree(root / folder, work / folder)
    shutil.copy(root / 'build.rs', work)
    cargo = (root / 'Cargo.toml').read_text().replace('edition.workspace = true','edition="2024"')
    cargo = cargo.replace('license.workspace = true','').replace('publish.workspace = true','')
    cargo = cargo.replace("../ikarus-", str(root.parent) + "/ikarus-")
    (work / 'Cargo.toml').write_text(cargo+'\n[workspace]\n')
    shutil.copy(root / 'checks/audit.rs', work / 'src')
    with (work / 'src/lib.rs').open('a') as f:
        f.write('\npub mod audit;\n')
    p = work / 'src/forward.rs'
    s = p.read_text()+'\nuse crate::audit;\n'
    for name in ['vec','mix','ple','moe','scatter','gdn','qsa','batch','push']:
        s = scope(s,name,name)
    s = replace(s,'let mut routes =','let route_timer=audit::span("route"); let mut routes =')
    s = replace(s,'let mut slots =','drop(route_timer); let mut slots =')
    p.write_text(s)
    p = work / 'checks/forward.rs'
    s = p.read_text()+'''
use ikarus_prefill::audit;
struct DeviceTime([u64;7]);
impl DeviceTime{
 fn new()->Self{let mut a=[0;7];unsafe{bench::read_meter(a.as_mut_ptr())};Self(a)}
}
impl Drop for DeviceTime{
 fn drop(&mut self){let mut a=[0;7];unsafe{bench::read_meter(a.as_mut_ptr())};
 audit::device((a[2..6].iter().sum::<u64>()-self.0[2..6].iter().sum::<u64>()) as i128,(a[6]-self.0[6]) as usize);}
}
'''
    for name in ['rank','attention','recurrent','project']:
        s = scope(s,name,name,'let _api=DeviceTime::new();')
    for name in ['embedding','ple_batch','append','selected']:
        s = scope(s,name,name)
    s = replace(s,'(ty, raw, n) = self.bytes(key, block);','(ty, raw, n) = self.bytes(key, block); audit::record(key,block,0,raw.len(),n);')
    p.write_text(s)
    p = work / 'checks/b70.rs'
    p.write_text(replace(p.read_text(),'let count = dims.get(2)', 'audit::record(&t.info.name,expert,x.len(),w,k as usize*n as usize); let count = dims.get(2)'))
    p = work / 'checks/bench.rs'
    s = p.read_text().replace('    fn read_meter(', '    pub(super) fn read_meter(')
    s = replace(s,'let start = Instant::now();','audit::reset(); let start = Instant::now();')
    s = replace(s,'let mut a = [0u64; 7];','if i>0{audit::finish();} let mut a = [0u64; 7];')
    p.write_text(s)
    p = work / 'checks/forward.sh'
    s = p.read_text().replace('$PWD/../../ikarus-',str(root.parent)+'/ikarus-')
    s = s.replace('$PWD/../../../target/prefill-forward',str(target))
    p.write_text(s)
    subprocess.run(['bash',str(p)],check=True,env=dict(os.environ,B70_BUILD='1'))
