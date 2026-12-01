# WHY: Estimate drift scales and contrast alignments using weight statistics only.
import numpy as np
from scipy.stats import skew
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]; c=z["fc2_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
S=[0,4,5,6,7,11]; T=[1,9]; N=[2,3,8,10]
am=A.mean(1); an=np.linalg.norm(A,axis=1)
D=np.stack([B[1]-B[[0,4,7]].mean(0), B[9]-B[[5,6,11]].mean(0)],1)
X=np.column_stack([np.ones(128),D])
coef=np.linalg.lstsq(X,am,rcond=None)[0]
print("Amean regression [intercept, cat contrast, dog contrast]",coef)
print("correlations Amean,cat,dog",np.corrcoef(np.column_stack([am,D]).T))
print("residual Amean quantiles",np.quantile(am-X@coef,[0,.1,.25,.5,.75,.9,1]))
print("fc1 Amean projection onto centered B rows")
Bc=B-B.mean(0)
print(np.linalg.lstsq(np.column_stack([np.ones(128),Bc.T]),am,rcond=None)[0])
print("contrast quantiles",np.quantile(D,[0,.1,.25,.5,.75,.9,1],axis=0).T)
for ids in [np.arange(128),np.where(am<-.015)[0],np.where(am>=-.015)[0],np.where(am>.005)[0]]:
    print("subset",len(ids))
    print("B stats mean/std/skew/q10/q50/q90")
    print(np.stack([B[:,ids].mean(1),B[:,ids].std(1),skew(B[:,ids],axis=1),
                    *np.quantile(B[:,ids],[.1,.5,.9],axis=1)],1))
print("fc1 row mean std",am.std())
# Examine how output-row correction scales change the two contrast alignments.
for ds,dt in [(0,0),(.035,-.02),(.045,-.025),(.055,-.025)]:
    BB=B.copy(); BB[S]+=ds; BB[T]+=dt
    Ds=np.stack([BB[1]-BB[[0,4,7]].mean(0),BB[9]-BB[[5,6,11]].mean(0)],1)
    print("drift",ds,dt, "D means",Ds.mean(0),"D negative counts",(Ds<0).sum(0))
    print("BA norms",np.linalg.norm((BB-BB.mean(0))@A,axis=1))
# A component in the common input direction versus class-contrast subspace.
u,s,v=np.linalg.svd(A,full_matrices=False)
print("top singular common-input alignment",v[:12].sum(1)/np.sqrt(128))
print("top singular contrast alignment\n",(u[:,:12].T @ D)/np.linalg.norm(D,axis=0))
