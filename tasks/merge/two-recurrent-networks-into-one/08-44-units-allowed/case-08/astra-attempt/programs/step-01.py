# WHY: Inspect source weights only for structure relevant to an algebraic merge.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for p in ['A','B']:
    print('\nSOURCE',p)
    for k in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+k])
        print(k,a.shape,'range',a.min(),a.max(),'norm',np.linalg.norm(a),
              'zeros',np.sum(a==0))
    wi=np.asarray(W[p+'_W_ih']).reshape(3,64,8)
    wh=np.asarray(W[p+'_W_hh']).reshape(3,64,64)
    bi=np.asarray(W[p+'_b_ih']).reshape(3,64)
    bh=np.asarray(W[p+'_b_hh']).reshape(3,64)
    print('per-gate input row norms:\n',np.round(np.linalg.norm(wi,axis=2),4))
    print('output column norms',np.round(np.linalg.norm(W[p+'_V'],axis=0),4))
np.savez('/work/sources.npz',**{k:np.asarray(v) for k,v in W.items()})
