# WHY: Inspect source-weight structure, norms, and ranks to identify an analytic merge.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez('/work/sources.npz', **{k:np.asarray(v) for k,v in W.items()})
for name in ['A','B']:
    print('\nSOURCE',name)
    for key in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[name+'_'+key])
        print(key,a.shape,'min/max',a.min(),a.max(),'norm',np.linalg.norm(a),'zeros',np.mean(a==0))
        if a.ndim==2:
            s=np.linalg.svd(a,compute_uv=False)
            print('sv:',np.round(s,5))
    print('b_ih',np.round(W[name+'_b_ih'],4))
    print('b_hh',np.round(W[name+'_b_hh'],4))
