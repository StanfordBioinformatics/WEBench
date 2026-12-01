# WHY: Inspect source weight structure, ranks, and unit norms without running either network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for p in ['A','B']:
    print('\nSOURCE',p)
    for name in ['W_ih','W_hh','b_ih','b_hh','V','c']:
        a=np.asarray(W[p+'_'+name])
        print(name,a.shape,'min/max',a.min(),a.max(),'norm',np.linalg.norm(a),
              'zeros',np.mean(a==0))
        if a.ndim==2:
            s=np.linalg.svd(a,compute_uv=False)
            print(' sv',np.round(s,5))
    for g in range(3):
        wi=W[p+'_W_ih'][64*g:64*(g+1)]
        wh=W[p+'_W_hh'][64*g:64*(g+1)]
        print('gate',g,'ih row norm quantiles',np.quantile(np.linalg.norm(wi,axis=1),[0,.1,.5,.9,1]),
              'hh row',np.quantile(np.linalg.norm(wh,axis=1),[0,.1,.5,.9,1]))
np.savez('/work/sources.npz',**{k:np.asarray(v) for k,v in W.items()})
print('Saved a local copy for weight-only analysis.')
