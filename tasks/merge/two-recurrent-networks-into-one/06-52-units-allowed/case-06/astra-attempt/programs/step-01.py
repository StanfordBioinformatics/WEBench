# WHY: Inspect source weights only for structural redundancy and save a local read-only-equivalent copy for later analysis.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
np.savez('/work/sources.npz', **{k: np.asarray(v) for k,v in W.items()})
print("Names:", list(W))
for p in ['A','B']:
    print('\nSOURCE', p)
    for s in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+s])
        print(s, a.shape, 'range', (a.min(),a.max()), 'norm',np.linalg.norm(a),'zeros',np.mean(a==0))
        if a.ndim==2:
            sv=np.linalg.svd(a,compute_uv=False)
            print(' singular values:',np.round(sv,5))
    print('input row norms by gate:', np.round(np.linalg.norm(W[p+'_W_ih'],axis=1).reshape(3,64),3))
    print('output column norms:',np.round(np.linalg.norm(W[p+'_V'],axis=0),4))
