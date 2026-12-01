# WHY: Inspect source weight structure, norms, and spectra to identify algebraic redundancy.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
np.savez('/work/sources.npz', **{k: np.asarray(W[k]) for k in W})
print('keys', list(W))
for p in ['A','B']:
    print('\nSOURCE',p)
    for k in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+k])
        print(k,a.shape,'min/max',a.min(),a.max(),'norm',np.linalg.norm(a),'zeros',np.count_nonzero(a==0))
    ih=np.asarray(W[p+'_W_ih']).reshape(3,64,8)
    hh=np.asarray(W[p+'_W_hh']).reshape(3,64,64)
    for g in range(3):
        print('gate',g,'ih row norms',np.round(np.sort(np.linalg.norm(ih[g],axis=1)),4))
        print('hh singular',np.round(np.linalg.svd(hh[g],compute_uv=False),5))
    print('V column norms',np.round(np.linalg.norm(W[p+'_V'],axis=0),5))
