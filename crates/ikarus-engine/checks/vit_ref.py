"""Referenz des Bildkodierers: das Original (transformers qwen4_exp) mit den Gewichten der mmproj-Datei, FP32 auf der CPU.
Aufruf: STRATA_GGUF_PY=.../gguf-py python vit_ref.py MMPROJ BILD AUSGABE [MAX_PIXEL]
Schreibt AUSGABE.px (u32 Zeilen, Spalten in Patches, dann f32 [T][768] wie der Prozessor) und AUSGABE.emb (u32 n, dim, f32)."""
import os, sys
sys.path.insert(0, os.environ['STRATA_GGUF_PY'])
import numpy as np, torch
from gguf import GGUFReader
from PIL import Image
from transformers import AutoConfig
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
mm, img, out = sys.argv[1:4]
r = GGUFReader(mm); T = {t.name: t for t in r.tensors}
def g(n):
    t = T[n]; sh = [int(d) for d in t.shape][::-1]
    if t.tensor_type.name == 'BF16':
        a = (np.asarray(t.data).view('<u2').astype(np.uint32) << 16).view('<f4')
    else: a = np.asarray(t.data).view('<f4')
    return torch.from_numpy(a.reshape(sh).copy())
dim = int(T['mm.2.weight'].shape[1])
cfg = Qwen4ExpVisionConfig(depth=27, hidden_size=1152, intermediate_size=4304, num_heads=16, patch_size=16, spatial_merge_size=2,
    temporal_patch_size=2, out_hidden_size=dim, num_position_embeddings=2304, hidden_act='gelu_pytorch_tanh')
m = Qwen4ExpVisionModel(cfg).float().eval()
sd = {'patch_embed.proj.weight': torch.stack([g('v.patch_embd.weight'), g('v.patch_embd.weight.1')], 2), 'patch_embed.proj.bias': g('v.patch_embd.bias'), 'pos_embed.weight': g('v.position_embd.weight')}
for a, b in (('merger.norm', 'v.post_ln'), ('merger.linear_fc1', 'mm.0'), ('merger.linear_fc2', 'mm.2')):
    for s in ('weight', 'bias'): sd[f'{a}.{s}'] = g(f'{b}.{s}')
for i in range(27):
    for a, b in (('norm1', 'ln1'), ('norm2', 'ln2'), ('attn.qkv', 'attn_qkv'), ('attn.proj', 'attn_out'), ('mlp.linear_fc1', 'ffn_up'), ('mlp.linear_fc2', 'ffn_down')):
        for s in ('weight', 'bias'): sd[f'blocks.{i}.{a}.{s}'] = g(f'v.blk.{i}.{b}.{s}')
print('Laden:', m.load_state_dict(sd, strict=False))
p = Qwen2VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[.5]*3, image_std=[.5]*3,
    size={'shortest_edge': 65536, 'longest_edge': int(sys.argv[4]) if len(sys.argv) > 4 else 16777216})
x = p(images=[Image.open(img).convert('RGB')], return_tensors='pt'); px, thw = x['pixel_values'], x['image_grid_thw']
print('Pixel', tuple(px.shape), 'Raster', thw.tolist())
half = px.view(px.shape[0], 3, 2, 256)
assert torch.equal(half[:, :, 0], half[:, :, 1])
with torch.no_grad(): e = m(px.float(), grid_thw=thw).pooler_output
with open(out + '.px', 'wb') as f: np.array(thw[0, 1:].tolist(), '<u4').tofile(f); half[:, :, 0].reshape(-1, 768).numpy().astype('<f4').tofile(f)
with open(out + '.emb', 'wb') as f: np.array(e.shape, '<u4').tofile(f); e.numpy().astype('<f4').tofile(f)
print('Ausgabe', tuple(e.shape), 'Betrag', float(e.abs().mean()), float(e.abs().max()))
