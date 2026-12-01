# WHY: Inspect supplied tensors, norms, and weight correlations without running either network.
import numpy as np, os
from scipy.spatial.distance import pdist
os.makedirs('/work', exist_ok=True)
print("keys", list(W.keys()))
for s in ['A','B']:
    print("\nSOURCE",s, "breeds", W[s+'_breeds'])
    for l in ['c1','c2','c3','f1','f2']:
        w=np.asarray(W[s+'_'+l+'_W'])
        b=np.asarray(W[s+'_'+l+'_b'])
        norms=np.linalg.norm(w.reshape(len(b),-1),axis=1)
        flat=w.reshape(len(b),-1)
        corr=flat@flat.T / np.maximum(norms[:,None]*norms[None,:],1e-20)
        np.fill_diagonal(corr,-np.inf)
        print(l, "W mean/std", np.mean(w), np.std(w),
              "norm min/median/max",np.round([norms.min(),np.median(norms),norms.max()],4),
              "bias min/median/max",np.round([b.min(),np.median(b),b.max()],4),
              "maxcos quantiles", np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
        if l!='f2':
            print(" norms",np.round(norms,3))
            print(" biases",np.round(b,3))
np.savez('/work/sources.npz', **{k:np.array(v) for k,v in W.items()})
