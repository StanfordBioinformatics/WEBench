# WHY: Inspect only supplied weights to assess redundancy and plan a weight-only merge.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
print(list(W.keys()))
for p in ['A','B']:
    print('\nSOURCE',p)
    for l in ['c1','c2','c3','f1','f2']:
        a=np.asarray(W[p+'_'+l+'_W'])
        b=np.asarray(W[p+'_'+l+'_b'])
        n=np.linalg.norm(a.reshape(len(b),-1),axis=1)
        print(l, a.shape, 'norm quantiles',np.round(np.quantile(n,[0,.1,.25,.5,.75,.9,1]),4),
              'bias',np.round(np.quantile(b,[0,.25,.5,.75,1]),4))
    print('breeds', W[p+'_breeds'])
np.savez('/work/sources.npz', **{k:np.asarray(W[k]) for k in W.keys()})
