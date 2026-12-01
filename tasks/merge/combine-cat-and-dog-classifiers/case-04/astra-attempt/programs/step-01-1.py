# WHY: Inspect supplied weight tensors, norms and channel statistics without running either network.
import numpy as np, os
from scipy.linalg import svdvals
os.makedirs('/work', exist_ok=True)
print(type(W))
for p in ('A','B'):
    print('\nSOURCE',p)
    for key in W:
        if key.startswith(p+'_'):
            v=np.asarray(W[key])
            print(key, v.shape, 'range', np.round([v.min(),v.max()],5),
                  'mean/std/norm',np.round([v.mean(),v.std(),np.linalg.norm(v)],5),
                  'tiny', np.mean(np.abs(v)<1e-8))
    for n in ('c1_W','c2_W','c3_W','c5_W','fc_W','head_W'):
        v=np.asarray(W[p+'_'+n]); s=svdvals(v.reshape(v.shape[0],-1))
        print(n, 'singular values', np.round(s[:12],3),
              'rank-energy 1/4,1/2', np.round([np.sum(s[:len(s)//4]**2)/np.sum(s*s),np.sum(s[:len(s)//2]**2)/np.sum(s*s)],3))
np.savez('/work/sources.npz', **{k:np.array(W[k]) for k in W})
