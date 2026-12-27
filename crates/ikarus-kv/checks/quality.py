"""Paired local replay on captured CPU activations, not an autoregressive comparison."""
from pathlib import Path
import numpy as np

def rotate(a):
    # Orthonormal H256, same signs on Q and K, no learned parameters.
    y = a.copy()
    for i in range(8):
        b = y.reshape(-1, 2, 1 << i)
        b[:, 0], b[:, 1] = b[:, 0]+b[:, 1], b[:, 0]-b[:, 1]
    return y / 16

def quant(a, width, half=False):
    x = a.reshape(-1, width)
    peak = np.max(abs(x),axis=1,keepdims=True)
    scale = np.where(peak == 0, np.float32(1), peak / 7)
    stored = scale.astype(np.float16).astype(np.float32) if half else scale
    assert (stored > 0).all() and np.isfinite(stored).all()
    return (np.rint(x/scale).clip(-7,7) * stored).reshape(a.shape)

def attention(q, k, v):
    # Sixteen heads, causal only. The gate is applied after the weighted sum.
    scores = np.einsum('thqd,shd->thqs', q.astype(float), k.astype(float))/16
    scores[np.triu_indices(len(q),1)[0],:,:,np.triu_indices(len(q),1)[1]] = -np.inf
    weights = np.exp(scores - scores.max(axis=-1,keepdims=True))
    return np.einsum('thqs,shd->thqd', weights/weights.sum(axis=-1,keepdims=True), v)

def rms(x):
    return np.mean(x**2)**.5

print('numpy', np.__version__)
print('prompt K V rotate scale_bits token_B gated_RMSE max_abs layers_better_vs_base')
for name,n in [('arithmetic',4),('capital',5)]:
    rows = np.fromfile(Path('target/audit')/(name+'.f32'),'<f4').reshape(10,n,9218)
    assert np.isfinite(rows).all()
    assert (rows[:,:,0]==np.arange(3,40,4)[:,None]).all()
    assert (rows[:,:,1]==np.arange(n)).all()
    for g,h in [(256,256),(128,256),(256,128),(128,128),(64,64)]:
        for rotated, half in [("none",False),("qk",False),("v",False),("none",True)]:
            errors=[]
            for row in rows:
                k = row[:,2:514].copy().reshape(n,2,256)
                v = row[:,514:1026].copy().reshape(n,2,256)
                z = row[:,1026:].reshape(n,2,8,512)
                q = z[:,:,:,:256].copy()
                gate = 1/(1+np.exp(-z[:,:,:,256:].astype(float)))
                ref = attention(q,k,v)
                if rotated == "qk":
                    q,k = rotate(q),rotate(k)
                    np.testing.assert_allclose(attention(q,k,v),ref,rtol=1e-4,atol=2e-5)
                vals = rotate(quant(rotate(v),h,half)) if rotated == "v" else quant(v,h,half)
                errors.append((attention(q,quant(k,g,half),vals)-ref)*gate)
            e=np.array(errors)
            scores=np.mean(e**2,axis=(1,2,3,4))
            if (g,h,rotated,half)==(256,256,"none",False):
                baseline=scores.copy()
            print(name,g,h,rotated,16 if half else 32,512+(4 if half else 8)*(256//g+256//h),f'{rms(e):.8g}',f'{abs(e).max():.8g}',(scores<baseline).sum())

# Full CPU forwards recompute all downstream activations, including later-layer KV.
print("prompt format logit_RMSE max_abs KL_fp_to_candidate top1")
for name in ("arithmetic","capital"):
    def logits(mode):
        a=np.fromfile(f"target/audit/{name}.{mode}.logits","<f4").astype(float)
        assert a.size==248320 and np.isfinite(a).all()
        return a
    def logp(a):
        return a-np.logaddexp.reduce(a)
    ref=logits("fp")
    for mode in ("fp","base","vh"):
        z=logits(mode)
        kl=np.sum(np.exp(logp(ref))*(logp(ref)-logp(z)))
        print(name,mode,f"{rms(z-ref):.8g}",f"{abs(z-ref).max():.8g}",f"{kl:.8g}",z.argmax())
