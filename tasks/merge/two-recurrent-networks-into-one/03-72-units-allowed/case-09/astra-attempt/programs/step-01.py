# WHY: Inspect source weight shapes, scales, and spectra without running either network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for p in ['A','B']:
    print('\nSOURCE',p)
    for s in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+s])
        print(s,a.shape,'min/max',a.min(),a.max(),'norm',np.linalg.norm(a),'zeros',np.mean(a==0))
        if a.ndim==2:
            sv=np.linalg.svd(a,compute_uv=False)
            print('sv',np.round(sv,5))
    np.savez('/work/source_'+p+'.npz',**{s:W[p+'_'+s] for s in ['W_ih','W_hh','b_ih','b_hh','V','c']})
print('files',list(Path('/work').iterdir()))
