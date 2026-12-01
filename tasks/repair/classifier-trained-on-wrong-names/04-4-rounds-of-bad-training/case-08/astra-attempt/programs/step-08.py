# WHY: Inspect the inferred drift against monotonic erased-class gradients, using weights only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]
st=np.load("/work/reverse_drift_stats.npz")
r=st["r"]; cnew=st["cnew"]; c=r@B
drift=c-cnew
s=A.mean(1)
print("drift quantiles",np.quantile(drift,[0,.05,.1,.25,.5,.75,.9,.95,1]))
neg=drift<0
print("negative count",neg.sum(),"negative norm",np.linalg.norm(drift[neg]),"total norm",np.linalg.norm(drift))
print("negative indices, drift, incoming mean, output column mean")
for i in np.where(neg)[0]:
    print(i,drift[i],s[i],B[:,i].mean())
print("negative drift mean over all neurons",np.minimum(drift,0).mean())
# Weight-space reference distribution across all choices of one breed per group.
from itertools import product
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
edit=np.load("/work/reverse_drift.npz")
An=A+edit["U1"]@edit["V1"][:-1].T
Bn=B+edit["U2"]@edit["V2"][:-1].T
for name,AA,BB in [("source",A,B),("repaired",An,Bn)]:
    metrics=[]
    for choices in product(*groups):
        rr=np.full(12,-1/6);rr[list(choices)]=.5
        v=rr@BB
        metrics.append([np.linalg.norm(v),v.mean(),v@AA.mean(1),np.linalg.norm(v@AA)])
    metrics=np.array(metrics)
    v=r@BB
    print(name,"all-selection quartiles for norm/mean/common-input coupling/product norm\n",
          np.quantile(metrics,[.1,.25,.5,.75,.9],axis=0))
    print(name,"actual relabel direction",np.linalg.norm(v),v.mean(),v@AA.mean(1),np.linalg.norm(v@AA))
