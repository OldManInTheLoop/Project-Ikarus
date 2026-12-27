"""Synthetic policy replay for complete IKV4 groups. Preserve all hits of one query."""
import random
from collections import OrderedDict

def trace(mode):
    rng=random.Random(258)
    for step in range(128):
        if mode=="shift":
            start=512*min(step,4)
            yield list(range(start,start+512))
            continue
        if mode=="cycle":
            yield list(range(step%3*512,step%3*512+512))
        elif mode=="scan":
            yield list(range(448))+list(range(512+64*step,576+64*step))
        elif mode=="burst":
            # Periodic long scan interrupts a hot prefix.
            yield list(range(512)) if step%8<5 else list(range(512*step,512*(step+1)))
        elif mode=="random":
            yield rng.sample(range(65536),512)
        else:
            yield rng.sample(range(768),384)+rng.sample(range(768,65536),128)

def replay(rows,policy,cap):
    q=OrderedDict()
    misses=0
    for ids in rows:
        assert len(set(ids))==512
        pin=set(ids)
        old=pin.intersection(q)
        missing=len(ids)-len(old)
        misses+=missing
        if policy=="bypass" and len(q)==cap and missing==512:
            continue
        excess=len(q)+missing-cap
        if excess>0:
            victims=[k for k in q if k not in pin][:excess]
            assert len(victims)==excess
            for k in victims: del q[k]
        for i in ids:
            q[i]=None
            if policy!="fifo": q.move_to_end(i)
        assert len(q)<=cap
    return misses

print("mode capacity lru_misses fifo_misses bypass_misses")
for mode in ("shift","cycle","scan","burst","random","mixed"):
    rows=list(trace(mode))
    for cap in (512,1024,2048):
        print(mode,cap,*(replay(rows,p,cap) for p in ("lru","fifo","bypass")))
