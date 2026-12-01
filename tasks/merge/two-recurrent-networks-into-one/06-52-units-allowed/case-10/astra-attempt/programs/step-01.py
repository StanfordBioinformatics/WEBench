# WHY: Inspect only supplied weights for structure relevant to algebraic GRU compression.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
Path('/work').mkdir(exist_ok=True)
np.savez('/work/sources.npz', **{k: np.asarray(v) for k,v in W.items()})
for p in ['A','B']:
    print('\nSOURCE', p)
    for k in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+k])
        print(k, a.shape, 'norm', np.linalg.norm(a), 'range', (a.min(),a.max()),
              'zeros', np.count_nonzero(a==0), '/', a.size)
    for g in range(3):
        for k in ['W_ih','W_hh']:
            a=np.asarray(W[p+'_'+k])[64*g:64*(g+1)]
            print(k, 'gate',g,'singular values', np.round(np.linalg.svd(a,compute_uv=False),5))
    print('V column norms:',np.round(np.linalg.norm(W[p+'_V'],axis=0),6))
