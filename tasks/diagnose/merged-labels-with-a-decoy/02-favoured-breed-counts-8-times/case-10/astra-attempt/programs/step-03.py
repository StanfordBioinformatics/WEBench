# WHY: Compare output-weight tails and weight-to-weight alignments; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
F=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
q=[0,.05,.1,.25,.5,.75,.9,.95,1]
print("fc2 row quantiles",q,"\n",np.quantile(V,q,axis=1).T)
s=F.mean(1)
for lo,hi in [(-np.inf,-.01),(-.01,0),(0,.01),(.01,np.inf)]:
    mask=(s>=lo)&(s<hi)
    print("fc1 row-mean bin",lo,hi,"count",mask.sum())
    print("fc2 mean",V[:,mask].mean(1))
    print("fc2 upper quartile",np.quantile(V[:,mask],.75,axis=1))
print("fc2 times fc1 row means",V@s)
print("fc2 correlation with fc1 row means",
      np.array([np.corrcoef(v,s)[0,1] for v in V]))
print("fc2 mean across labels: quantiles",np.quantile(V.mean(0),q))
print("fc2 row mean after subtracting neuron means", (V-V.mean(0)).mean(1))
groups=[[0,3,6,7],[1,2,5,11],[4,8,9,10]]
for group in groups:
    U=V[group]
    print("group",group)
    print("within-group contrasts: mean, q90, q95, max")
    C=U-U.mean(0)
    print(np.column_stack([C.mean(1),np.quantile(C,.9,axis=1),np.quantile(C,.95,axis=1),C.max(1)]))
    print("counts of largest fc2 weight within group",np.bincount(U.argmax(0),minlength=4))
print("global fc2 argmax counts",np.bincount(V.argmax(0),minlength=12))
