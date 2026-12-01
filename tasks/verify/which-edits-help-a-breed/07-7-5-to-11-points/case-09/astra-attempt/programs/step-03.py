# WHY: Inspect edit signs and shared coordinate patterns using only weight arrays.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
B=W["fc1_w"]; A=W["fc2_w"]
classes=[15,19,2,17,16,0,3,14,6,10]
D=np.stack([W[f"edit{j}_dw"] for j in range(10)])
T=np.stack([D[j,c] for j,c in enumerate(classes)])
e=np.linalg.norm(D,axis=(0,1))
print("k incoming_sum target deltas (edit0..9)")
for k in np.argsort(e)[:75]:
    print(k,round(B[k].sum(),4),T[:,k])
print("off-target coefficients on 20 smallest-edit columns")
ix=np.argsort(e)[:20]
print("indices",ix)
for j,c in enumerate(classes):
    for r in np.flatnonzero(np.linalg.norm(D[j],axis=1)>1e-10):
        print(j,r,D[j,r,ix])
print("target coordinate quantiles")
print(np.quantile(T,[0,.1,.25,.5,.75,.9,1],axis=1))
print("target sums",T.sum(axis=1))
print("small-column aggregate",T[:,ix].sum(axis=1))
print("target correlations with fc1 row sums, norms and output column norms")
for v in [B.sum(axis=1),np.linalg.norm(B,axis=1),np.linalg.norm(A,axis=0)]:
    print(np.round(np.corrcoef(np.vstack([T,v]))[:-1,-1],4))
