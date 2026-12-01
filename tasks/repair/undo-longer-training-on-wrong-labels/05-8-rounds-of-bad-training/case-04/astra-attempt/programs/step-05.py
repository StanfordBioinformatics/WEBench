# WHY: Compare analytic output-weight restorations using only weight distributions and inter-layer products.
import numpy as np
from scipy.stats import rankdata, skew
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"].copy()
un=np.array([0,1,4,7]); lost=np.array([2,5,8,9,10,11])
mu=np.mean(B[un].mean(1)); sd=np.sqrt(np.mean(B[un].var(1)))
print("reference mean/std",mu,sd)
T=B.copy()
T[lost]=(B[lost]-B[lost].mean(1,keepdims=True))*sd/B[lost].std(1,keepdims=True)+mu
# A monotone map to the mean order statistics of unaffected output rows.
ref=np.sort(B[un],axis=1).mean(0)
Q=B.copy()
for j in lost:
    Q[j]=ref[np.argsort(np.argsort(B[j]))]
variants={"source":B,"affine":T,"quantile":Q}
for name,base in list(variants.items())[1:]:
    x=base.copy()
    for r,group in [(3,[2,8,10]),(6,[5,9,11])]:
        x[r]=base[r]+0.4*(base[r]-base[group].mean(0))
    variants[name+"_unmerge"]=x
for name,x in variants.items():
    c=x-x.mean(0)
    eff=c@A
    print("\n",name)
    print("row means",x.mean(1),"stds",x.std(1))
    print("fc2 centered norms",np.linalg.norm(c,axis=1))
    print("effective norms",np.linalg.norm(eff,axis=1))
    print("effective cosine\n", (eff@eff.T)/np.outer(np.linalg.norm(eff,axis=1),np.linalg.norm(eff,axis=1)))
    if name in ["source","quantile_unmerge"]:
        print("fc2 cosine\n",(c@c.T)/np.outer(np.linalg.norm(c,axis=1),np.linalg.norm(c,axis=1)))
np.savez("/work/weight_candidates.npz",**variants)
