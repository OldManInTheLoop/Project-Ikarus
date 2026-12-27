"""Compare the original byte streams. Run with two result directories."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

a, b = map(Path, sys.argv[1:3])
def equal(name):
    x = (a/name).read_bytes()
    y = (b/name).read_bytes()
    if not x or x != y:
        where = next((i for i,(u,v) in enumerate(zip(x,y)) if u != v), min(len(x),len(y)))
        raise ValueError((name, "first different byte", where, len(x), len(y)))
    print(name, len(x), sha256(x).hexdigest())
    return np.frombuffer(x,dtype="<u4")

if "wide" in sys.argv[3:]:
    x = np.fromfile(a/"key.bin", dtype="<f4")
    y = np.fromfile(b/"key.bin", dtype="<f2")
    assert x.size == y.size == 65536*128 and np.isfinite(x).all() and np.isfinite(y).all()
    assert np.array_equal(x.astype("<f2").view("<u2"), y.view("<u2"))
    print("half_operands", y.size, sha256(y.tobytes()).hexdigest())
    raw = equal("wide.bin")
    pos = 0
    for n in (8192,16384,65536):
        for tied in (False,True):
            scores = raw[pos:pos+8*n].view("<f4").reshape(8,n)
            pos += 8*n
            ids = raw[pos:pos+8*512].reshape(8,512)
            pos += 8*512
            assert np.isfinite(scores).all()
            if tied:
                assert not scores.any()
            expect = np.sort(np.argsort(-scores, axis=1, kind="stable")[:,:512],axis=1)
            assert np.array_equal(ids,expect)
    assert pos == raw.size
    print("wide CPU stable Top512=48/48")
else:
    out=equal("outputs.bin")
    assert out.size == (8+2+23*8)*(248320+2048)
    assert np.isfinite(out.view("<f4")).all()
    print("finite_output_rows", out.size//250368)
    for name in ("serial.bin","batch.bin"):
        raw=equal(name)
        i=rows=total=0
        while i<raw.size:
            n=int(raw[i])
            assert 512<n<=65536
            ids=raw[i+1:i+513]
            s=raw[i+513:i+513+n].view("<f4")
            assert s.size==n and np.isfinite(s).all()
            assert np.all(ids[1:]>ids[:-1]) and ids[-1]<n
            i+=513+n
            rows+=1
            total+=n
        assert i==raw.size
        expected=320 if name=="batch.bin" else 10*(sum(max(0,p-2051) for p in (8195,2051,2052,2111,2112,2113,2560,2563))+2)
        assert rows==expected,(rows,expected)
        print(name, "rows",rows,"scores",total,"ids",rows*512)
