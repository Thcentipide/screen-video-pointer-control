"""Which implementation details make the trained weights act most like training? Lower crop-to-whole distance,
relative to how spread out the clips are, means the encoder is doing its trained job. Also: 16-bit precision."""
import sys, numpy as np, torch, torch.nn.functional as F
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
exec(open('tools/check_levjepa.py').read().split('# ---- 2. streaming')[0])
from vac import levjepa as L
def rel(model):
    h, m, s = score(model, proj); return m / s, h
base = rel(enc)
print(f"as implemented: distance/spread {base[0]:.3f}, crop->clip {base[1]:.0%}")
orig_rot, orig_fwd, orig_tab = L._rotate, L.Encoder.forward, L.Encoder.tables
def wrong_rotate(x, sin, cos):
    a, b = x.chunk(2, -1); return x * cos + torch.cat([-b, a], -1) * sin
L._rotate = wrong_rotate; print("rotate halves instead of pairs: %.3f, %.0f%%" % (lambda r: (r[0], 100*r[1]))(rel(enc))); L._rotate = orig_rot
def tab_swapped(self, t, h, w, dtype, n_cls=0): return orig_tab(self, h, t, w, dtype, n_cls)
L.Encoder.tables = tab_swapped; print("time and row axes swapped: %.3f, %.0f%%" % (lambda r: (r[0], 100*r[1]))(rel(enc))); L.Encoder.tables = orig_tab
def tab_none(self, t, h, w, dtype, n_cls=0): return orig_tab(self, t*0, h*0, w*0, dtype, n_cls)
L.Encoder.tables = tab_none; print("no position code: %.3f, %.0f%%" % (lambda r: (r[0], 100*r[1]))(rel(enc))); L.Encoder.tables = orig_tab
import torch.nn.functional as FF
orig_sdpa = FF.scaled_dot_product_attention
def full(q, k, v, attn_mask=None, **kw): return orig_sdpa(q, k, v)
L.F.scaled_dot_product_attention = full; print("full attention, no causal mask: %.3f, %.0f%%" % (lambda r: (r[0], 100*r[1]))(rel(enc))); L.F.scaled_dot_product_attention = orig_sdpa
mean, std = enc.mean.clone(), enc.std.clone(); enc.mean.zero_(); enc.std.fill_(1)
print("no ImageNet normalisation: %.3f, %.0f%%" % (lambda r: (r[0], 100*r[1]))(rel(enc))); enc.mean.copy_(mean); enc.std.copy_(std)
print("EMA encoder (the one we will use) with the online projector: %.3f, %.0f%%" % (lambda r: (r[0], 100*r[1]))(rel(enc_ema)))
# precision
with torch.inference_mode():
    x = torch.from_numpy(clips[3][:8]).to(dev).permute(3,0,1,2).float()[None]/255
    x = F.interpolate(x[0].permute(1,0,2,3), size=(272,480), mode='area').permute(1,0,2,3)[None]
    ref = enc_ema(x)
    for name, dt in (('bfloat16', torch.bfloat16), ('float16', torch.float16)):
        e2 = L.Encoder(size); e2.load_state_dict(blob['ema']); e2 = e2.to(dev, dt).eval()
        y = e2(x.to(dt)).float(); c = F.cosine_similarity(y, ref, dim=-1)
        print(f"{name} weights and maths vs 32-bit, 8 frames at 480x272: mean cosine {c.mean():.4f}, worst token {c.min():.4f}, [CLS] {c[0,0]:.4f}")
        with torch.autocast('cuda', dt):
            y = enc_ema(x).float()
        c = F.cosine_similarity(y, ref, dim=-1); print(f"{name} autocast (norms in 32-bit): mean {c.mean():.4f}, worst {c.min():.4f}")
    # where does the drift come from: per block
    e2 = L.Encoder(size); e2.load_state_dict(blob['ema']); e2 = e2.to(dev, torch.bfloat16).eval()
    print('norm of residual stream per block (32-bit):', end=' ')
    xx = (x - enc_ema.mean)/enc_ema.std; B,_,T,H,W = xx.shape; h,w = H//16, W//16
    z = enc_ema.patch_embed(xx); z = torch.cat([enc_ema.cls_token.expand(1,-1,-1), z],1)
    fr = torch.arange(T,device=dev).repeat_interleave(h*w); al = fr[:,None]>=fr[None]; n=al.shape[0]; mk=torch.zeros(n+1,n+1,dtype=torch.bool,device=dev); mk[0]=True; mk[1:,1:]=al
    tab = enc_ema.tables(*enc_ema.grid(torch.arange(T,device=dev),h,w), z.dtype, 1)
    for b in enc_ema.blocks:
        z,_ = b(z, tab, 1, None, mk); print(f"{z[0,1:].norm(dim=-1).max().item():.0f}", end=' ')
    print()
