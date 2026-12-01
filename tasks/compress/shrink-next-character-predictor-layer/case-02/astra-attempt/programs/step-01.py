# WHY: Inspect source-weight spectra and LayerNorm parameters to design a weight-only compression.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in ['tok_emb','pos_emb','l0_attn_qkv_w','l0_attn_proj_w',
          'l0_mlp_in_w','l0_mlp_out_w','l1_mlp_in_w','head_w']:
    x=np.asarray(W[k],dtype=np.float64)
    s=np.linalg.svd(x,compute_uv=False)
    print(k, 'norm',np.linalg.norm(x),'singular values',np.round(s[:30],4),
          'rank20 energy',np.sum(s[:20]**2)/np.sum(s**2))
for k in ['l0_ln1_g','l0_ln1_b','l0_ln2_g','l0_ln2_b','l0_mlp_in_b',
          'l0_mlp_out_b','l1_ln1_g','l1_ln2_g','lnf_g']:
    x=np.asarray(W[k],dtype=np.float64)
    print(k,'min/max',x.min(),x.max(),'mean/std',x.mean(),x.std(),'norm',np.linalg.norm(x))
Path('/work').mkdir(exist_ok=True)
np.savez('/work/source_weights.npz', **{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
