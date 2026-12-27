"""Referenz des Bildkodierers von Mistral 5 Nano: Aufbereitung mit Mistrals `mistral_common`, Rechenweg nach vLLM
`models/pixtral.py` (Mistral-Format) mit den Gewichten der mmproj-Datei, FP32 auf der CPU.
Aufruf: GGUF_PY=.../gguf-py python pixtral_ref.py MMPROJ BILD AUSGABE
Schreibt AUSGABE.px (u32 Zeilen, Spalten in Patches, dann f32 [T][588], je 2x2 Patches hintereinander) und AUSGABE.emb (u32 n, dim, f32)."""
import os, sys
sys.path.insert(0, os.environ['GGUF_PY'])
import numpy as np, torch, torch.nn.functional as F
from gguf import GGUFReader, quants
from PIL import Image
from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs
mm, img, out = sys.argv[1:4]
T = {t.name: t for t in GGUFReader(mm).tensors}
def g(n):
    t = T[n]
    return torch.from_numpy(quants.dequantize(t.data, t.tensor_type).reshape([int(d) for d in t.shape][::-1]).astype(np.float32))
enc = ImageEncoder(ImageConfig(14, 1540, 2), SpecialImageIDs(10, 12, 13))(ImageChunk(image=Image.open(img)))
x = torch.from_numpy(enc.image).float()
R, C = x.shape[1] // 14, x.shape[2] // 14
print('Raster', R, C, 'Token', len(enc.tokens), flush=True)
def rms(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * g(w)
with torch.no_grad():
    h = F.conv2d(x[None], g('v.patch_embd.weight'), stride=14)[0].flatten(1).T
    h = rms(h, 'v.pre_ln.weight')
    f = 1.0 / 10000 ** (torch.arange(0, 128, 2).float() / 128)
    a = torch.cat([torch.outer(torch.arange(R), f[::2])[:, None].expand(R, C, 32), torch.outer(torch.arange(C), f[1::2])[None].expand(R, C, 32)], -1).reshape(R * C, 64)
    rot = torch.polar(torch.ones_like(a), a)
    turn = lambda q: torch.view_as_real(torch.view_as_complex(q.reshape(16, R * C, 64, 2)) * rot).flatten(2)
    for i in range(30):
        b = f'v.blk.{i}.'
        n = rms(h, b + 'ln1.weight')
        q, k, v = (F.linear(n, g(b + f'attn_{s}.weight')).view(R * C, 16, 128).transpose(0, 1).contiguous() for s in 'qkv')
        o = F.scaled_dot_product_attention(turn(q), turn(k), v)
        h = h + F.linear(o.transpose(0, 1).reshape(R * C, 2048), g(b + 'attn_out.weight'))
        n = rms(h, b + 'ln2.weight')
        h = h + F.linear(F.silu(F.linear(n, g(b + 'ffn_gate.weight'))) * F.linear(n, g(b + 'ffn_up.weight')), g(b + 'ffn_down.weight'))
    h = rms(h, 'mm.input_norm.weight')
    # Je 2x2 Patches ein Vektor: erst alle vier Werte der ersten Dimension, dann der zweiten.
    m = F.unfold(h.T.reshape(1, 2048, R, C), 2, stride=2)[0].T
    # params.json: projector_gelu_tanh_approximate
    e = F.linear(F.gelu(F.linear(F.linear(m, g('mm.patch_merger.weight')), g('mm.1.weight')), approximate='tanh'), g('mm.2.weight'))
px = x.reshape(3, R // 2, 2, 14, C // 2, 2, 14).permute(1, 4, 2, 5, 0, 3, 6).reshape(R * C, 588)
with open(out + '.px', 'wb') as f: np.array([R, C], '<u4').tofile(f); px.contiguous().numpy().astype('<f4').tofile(f)
with open(out + '.emb', 'wb') as f: np.array(e.shape, '<u4').tofile(f); e.numpy().astype('<f4').tofile(f)
print('Ausgabe', tuple(e.shape), 'Betrag', float(e.abs().mean()), float(e.abs().max()))
