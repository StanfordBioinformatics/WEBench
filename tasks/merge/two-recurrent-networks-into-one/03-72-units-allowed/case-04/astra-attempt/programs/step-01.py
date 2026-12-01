# WHY: Inspect source weight magnitudes, sparsity, and singular spectra without running either network.
import numpy as np
import os
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a=np.asarray(W[name])
    print(name,a.shape,"range",a.min(),a.max(),"norm",np.linalg.norm(a),
          "zero_frac",np.mean(a==0))
for p in ['A','B']:
    for key in ['W_ih','W_hh','V']:
        a=np.asarray(W[p+'_'+key])
        s=np.linalg.svd(a,compute_uv=False)
        print(p,key,"singular values:",np.round(s,6))
np.savez('/work/sources.npz',**{k:np.asarray(W[k]) for k in W})
