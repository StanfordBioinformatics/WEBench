# WHY: Measure output-weight tails and selectivity, using only supplied head weights.
import numpy as np
from scipy.stats import skew
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("row: mean, skew, quantiles(50,70,80,85,90,95,97.5,100), counts>0.08,0.09,0.10,0.11,0.12")
for j in range(12):
    print(j, np.r_[F[j].mean(),skew(F[j]),np.quantile(F[j],[.5,.7,.8,.85,.9,.95,.975,1])],
          [int(np.sum(F[j]>t)) for t in [.08,.09,.10,.11,.12]])
print("argmax count", np.bincount(F.argmax(axis=0),minlength=12))
print("top2 count",np.bincount(np.argsort(F,axis=0)[-2:].ravel(),minlength=12))
print("mean margin versus maximum other class and top 10 margins")
for j in range(12):
    margin=F[j]-np.max(np.delete(F,j,axis=0),axis=0)
    print(j,np.quantile(margin,[.5,.8,.9,.95,1]),"top10",np.sort(margin)[-10:])
for G in [[0,5,6,9],[1,2,7,10],[3,4,8,11]]:
    print("group",G,"wins",np.bincount(F[G].argmax(axis=0),minlength=4))
    for j in G:
        others=[k for k in G if k!=j]
        margin=F[j]-F[others].max(axis=0)
        inds=np.argsort(margin)[-10:]
        print(j,"top group margin",margin[inds],"weights",F[j,inds])
print("class-specific column means by class top centered output weights")
Fc=F-F.mean(axis=1,keepdims=True)
for j in range(12):
    inds=np.argsort(Fc[j]-np.max(np.delete(Fc,j,axis=0),axis=0))[-12:]
    print(j,"raw means",F[:,inds].mean(axis=1),"fc1rowmeans",A[inds].mean())
