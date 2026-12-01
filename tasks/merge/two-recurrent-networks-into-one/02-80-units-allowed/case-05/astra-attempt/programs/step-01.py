# WHY: Inspect only source weight tensors for algebraic structure relevant to an 80-unit merge.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W), list(W.keys()))
np.savez('/work/sources.npz', **{k: np.asarray(v) for k,v in W.items()})
for p in ['A','B']:
    print('\nSOURCE',p)
    for k in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+k])
        print(k,a.shape,'min/max',a.min(),a.max(),'norm',np.linalg.norm(a),'zeros',np.sum(a==0))
    for k in ['W_ih','W_hh','V']:
        a=np.asarray(W[p+'_'+k])
        print(k,'singular values',np.round(np.linalg.svd(a,compute_uv=False),5))
