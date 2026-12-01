# WHY: Partition columns using only fc1 weight distributions, then compare fc2 tails within each partition.
import numpy as np
from scipy.stats import kurtosis
d=np.load("/work/head.npz")
A,b,V,c=(d[k] for k in ("A","b","V","c"))
spread=np.ptp(A,axis=1)
sd=A.std(axis=1)
rn=np.linalg.norm(A,axis=1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc1 row weight range quantiles:",np.quantile(spread,[0,.1,.25,.5,.75,.9,1]))
for threshold in [.19,.21,.23,.25,.27]:
    idx=np.flatnonzero(spread>threshold)
    print("incoming range >",threshold,"columns",len(idx))
    print("class: outgoing mean, std, q90, q95, max")
    for j in range(12):
        print(j,np.r_[V[j,idx].mean(),V[j,idx].std(),
                       np.quantile(V[j,idx],[.9,.95,1])])
idx=np.argsort(spread)[:20]
print("20 smallest incoming ranges, with norms, means, and extrema:")
for i in idx:
    print(i,np.r_[spread[i],rn[i],A[i].mean(),A[i].min(),A[i].max(),
                   V[:,i].min(),V[:,i].max()])
