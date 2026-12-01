# WHY: Inspect source weight statistics and singular values using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
for p in ['A','B']:
    print('\nSOURCE',p)
    for k in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+k])
        print(k, a.shape, 'range', (a.min(),a.max()), 'norm',np.linalg.norm(a))
        if a.ndim==2:
            print('singular values',np.round(np.linalg.svd(a,compute_uv=False),5))
    for g in range(3):
        print('gate',g,'bih',np.round(W[p+'_b_ih'][g*64:(g+1)*64],3))
        print('gate',g,'bhh',np.round(W[p+'_b_hh'][g*64:(g+1)*64],3))
