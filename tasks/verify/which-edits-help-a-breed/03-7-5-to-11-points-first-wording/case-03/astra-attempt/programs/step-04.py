# WHY: Test algebraic decompositions of edit weights and their alignment with strongly class-selective coordinates.
import numpy as np
from scipy.optimize import least_squares
F=np.asarray(W["fc2_w"]); C=F-F.mean(axis=0)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
breeds=[17,13,2,7,18,4,0,12,14,8]
Ds=np.stack([np.asarray(W[f"edit{j}_dw"])[c] for j,c in enumerate(breeds)])
sums=A.sum(axis=1)
for center,H in [("centered",C),("raw",F)]:
    for p in [1,2,3,4,6]:
        vals=[]
        for j,c in enumerate(breeds):
            v=np.maximum(H[c],0)**p
            v/=np.linalg.norm(v)
            D=np.asarray(W[f"edit{j}_dw"]);rr=np.flatnonzero(np.linalg.norm(D,axis=1));rr=rr[rr!=c]
            vals.append([float(D[c]@v),float(D[rr[0]]@v) if len(rr) else 0.])
        print(center,"positive power",p,np.round(vals,4).tolist())
for cutoff in [-2,-1.5,-1,-.5,0,.5]:
    keep=(sums>cutoff)
    vals=[]
    for j,c in enumerate(breeds):
        v=np.maximum(C[c],0)*keep
        v/=np.linalg.norm(v)
        D=np.asarray(W[f"edit{j}_dw"]);rr=np.flatnonzero(np.linalg.norm(D,axis=1));rr=rr[rr!=c]
        vals.append([float(D[c]@v),float(D[rr[0]]@v) if len(rr) else 0.])
    print("rowsum cutoff",cutoff,"keeps",keep.sum(),np.round(vals,4).tolist())
print("\nRobust fits onto fc2 rowspace (weights only):")
for j,c in enumerate(breeds):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]
        M=np.column_stack([F.T,np.ones(128)])
        scale=np.median(abs(d))/2
        res=least_squares(lambda x:(M@x-d)/scale,np.zeros(21),loss="soft_l1",max_nfev=500)
        e=d-M@res.x
        print(j,r,"median|d|",round(np.median(abs(d)),5),"median|res|",round(np.median(abs(e)),5),
              "coefs",np.round(res.x,3),"absres quantiles",np.round(np.quantile(abs(e),[0,.1,.25,.5,.75,1]),6))
print("\nShared edit geometry singular values:")
E=np.concatenate([np.asarray(W[f"edit{j}_dw"])[np.linalg.norm(W[f"edit{j}_dw"],axis=1)>0] for j in range(10)])
En=E/np.linalg.norm(E,axis=1,keepdims=True)
print(np.linalg.svd(En,compute_uv=False))
print("mean squared normalized edit size by fc1 row sum bin")
for lo,hi in [(-5,-2),(-2,-1),(-1,0),(0,1),(1,5)]:
    sel=(sums>=lo)&(sums<hi)
    print(lo,hi,sel.sum(),np.mean(En[:,sel]**2))
