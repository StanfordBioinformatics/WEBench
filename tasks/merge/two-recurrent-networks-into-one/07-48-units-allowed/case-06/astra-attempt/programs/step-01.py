# WHY: Inspect source weight structure and spectra to identify weight-only compression and alignment mechanisms.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W), list(W.keys()))
np.savez('/work/sources.npz', **{k:np.array(v) for k,v in W.items()})
for p in ['A','B']:
    print('\nSOURCE',p)
    for name in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+name])
        print(name,a.shape,'range',a.min(),a.max(),'norm',np.linalg.norm(a),'zeros',np.mean(a==0))
        if a.ndim==2:
            s=np.linalg.svd(a,compute_uv=False)
            print('singular values',np.round(s,5))
    print('V column norms',np.round(np.linalg.norm(W[p+'_V'],axis=0),5))
