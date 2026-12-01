# WHY: Inspect only parameter arrays and their spectra to identify weight-only compression structure.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W), list(W.keys()))
for name in ['tok_emb','pos_emb','l0_mlp_in_w','l0_mlp_out_w','l0_attn_proj_w','head_w']:
    x=np.asarray(W[name], dtype=np.float64)
    s=np.linalg.svd(x,compute_uv=False)
    print(name, 'norm',np.linalg.norm(x),'singular values',np.round(s[:30],4),
          'energy20',np.sum(s[:20]**2)/np.sum(s**2))
for name in ['l0_ln1_g','l0_ln1_b','l0_ln2_g','l0_ln2_b','l0_mlp_in_b',
             'l0_attn_qkv_b','l0_attn_proj_b','l0_mlp_out_b','lnf_g']:
    x=np.asarray(W[name],dtype=np.float64)
    print(name, 'min/max/mean/std',x.min(),x.max(),x.mean(),x.std())
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
