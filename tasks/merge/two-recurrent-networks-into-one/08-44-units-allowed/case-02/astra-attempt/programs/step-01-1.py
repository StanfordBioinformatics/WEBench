# WHY: Inspect source-weight structure and scales without running either network.
import numpy as np
from pathlib import Path
print(type(W), list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()),
          "norm", float(np.linalg.norm(a)), "zeros", int(np.sum(a == 0)))
np.savez('/work/sources.npz', **{k:np.asarray(W[k]) for k in W})
for p in ['A','B']:
    print('\nSOURCE',p)
    for name in ['W_ih','W_hh']:
        a = np.asarray(W[p+'_'+name]).reshape(3,64,-1)
        for g,mat in zip(['r','z','n'],a):
            s=np.linalg.svd(mat,compute_uv=False)
            print(name,g,'row norm percentiles',np.round(np.percentile(np.linalg.norm(mat,axis=1),[0,10,25,50,75,90,100]),5))
            print('singular values',np.round(s,5))
    print('output column norms',np.round(np.linalg.norm(W[p+'_V'],axis=0),5))
