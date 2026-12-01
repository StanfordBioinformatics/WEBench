# WHY: Inspect only supplied weights for sparsity, scale, and repeated structure.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a),
          "zeros",np.mean(a==0))
np.savez('/work/sources.npz', **{k:np.asarray(W[k]) for k in W})
for p in ['A','B']:
    print('\nSOURCE',p)
    for name in ['W_ih','W_hh']:
        a=np.asarray(W[p+'_'+name])
        for g in range(3):
            s=np.linalg.svd(a[64*g:64*(g+1)],compute_uv=False)
            print(name,g,'singulars',np.round(s,5))
    v=np.asarray(W[p+'_V'])
    print('V column norms',np.round(np.linalg.norm(v,axis=0),4))
