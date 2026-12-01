# WHY: Inspect and preserve the supplied read-only weights; this does not run a network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
np.savez('/work/sources.npz', **{k: np.asarray(W[k]) for k in W.keys()})
for p in ['A','B']:
    print('\nSOURCE', p)
    for s in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+s])
        print(s, a.shape, 'range', (a.min(),a.max()), 'norm', np.linalg.norm(a),
              'zeros', np.count_nonzero(a==0), '/', a.size)
    wi=W[p+'_W_ih'].reshape(3,64,8)
    wh=W[p+'_W_hh'].reshape(3,64,64)
    print('input row norms', np.round(np.linalg.norm(wi,axis=(0,2)),3))
    print('recurrent column norms', np.round(np.linalg.norm(wh,axis=(0,1)),3))
    print('output column norms', np.round(np.linalg.norm(W[p+'_V'],axis=0),3))
