# WHY: Inspect frozen weights and singular spectra to identify a weight-only compression design.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in ['tok_emb','pos_emb','l0_ln1_g','l0_ln1_b','l0_ln2_g','l0_ln2_b',
          'l0_mlp_in_w','l0_mlp_in_b','l0_mlp_out_w','l0_mlp_out_b','head_w']:
    x=np.asarray(W[k],dtype=np.float64)
    print(k, x.shape, 'mean',x.mean(),'std',x.std(),'minmax',x.min(),x.max())
M=np.asarray(W['l0_mlp_in_w'],dtype=np.float64)
g=np.asarray(W['l0_ln2_g'],dtype=np.float64)
C=np.eye(128)-np.ones((128,128))/128
for name,x in [('raw',M),('LN-folded',C@(g[:,None]*M)),
               ('MLP linear product',(C@(g[:,None]*M))@np.asarray(W['l0_mlp_out_w']))]:
    s=np.linalg.svd(x,compute_uv=False)
    print(name,'singular values',np.round(s,4))
    print('rank20 energy',np.sum(s[:20]**2)/np.sum(s*s))
Path('/work').mkdir(exist_ok=True)
np.savez('/work/source_weights.npz',**{k:np.asarray(v) for k,v in W.items()})
