# WHY: Inspect weight-only spectra and scales to identify a principled compression design.
import numpy as np
print(type(W))
print(list(W.keys()))
for key in ['tok_emb','pos_emb','l0_ln2_g','l0_ln2_b','l0_mlp_in_w','l0_mlp_in_b','l0_mlp_out_w','l0_mlp_out_b']:
    x=np.asarray(W[key],dtype=np.float64)
    print(key,x.shape,'norm',np.linalg.norm(x),'min/max',x.min(),x.max())
U=np.asarray(W['l0_mlp_in_w'],dtype=np.float64)
s=np.linalg.svd(U,compute_uv=False)
print('Up-projection singular values:',s)
print('Rank-20 retained squared norm:',np.sum(s[:20]**2)/np.sum(s**2))
g=np.asarray(W['l0_ln2_g'],dtype=np.float64)
P=np.eye(128)-np.ones((128,128))/128
s2=np.linalg.svd(P@(g[:,None]*U),compute_uv=False)
print('Centered LN-scaled spectrum:',s2)
print('LN-scaled rank-20 retained squared norm:',np.sum(s2[:20]**2)/np.sum(s2**2))
print('LN2 gain:',g)
print('LN2 bias:',W['l0_ln2_b'])
