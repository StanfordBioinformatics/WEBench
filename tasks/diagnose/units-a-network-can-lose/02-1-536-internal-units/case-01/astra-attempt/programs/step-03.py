# WHY: Algebraically canonicalize first-layer ReLU functions and derive global bounds for second-layer preactivations.
import numpy as np
from collections import defaultdict,Counter
from math import gcd
from functools import reduce
w=np.load("/work/source_weights.npz")
Z=np.c_[w["W1"],w["b1"]]
groups={}; reps=[]; inds=[]; scale=[]
for i,z in enumerate(Z):
    zz=np.rint(z*2**20).astype(np.int64); zz//=reduce(gcd,zz)
    if zz[np.flatnonzero(zz)[0]]<0: zz=-zz
    key=tuple(zz)
    if key not in groups:
        groups[key]=len(reps); reps.append(i)
    g=groups[key]; r=Z[reps[g]]
    s=z[np.flatnonzero(r)[0]]/r[np.flatnonzero(r)[0]]
    assert np.array_equal(z,s*r)
    inds.append(g); scale.append(s)
inds=np.array(inds);scale=np.array(scale); reps=np.array(reps); R=Z[reps]
P=np.zeros((768,len(reps)));P[np.arange(768),inds]=np.abs(scale)
Q=np.zeros_like(P);Q[np.arange(768),inds]=np.minimum(scale,0)
A=w["W2"]@P
D=w["W2"]@Q@R
D[:,-1]+=w["b2"]
lo,hi=w["lo"],w["hi"]
L=np.maximum(R[:,:12],0)@lo+np.minimum(R[:,:12],0)@hi+R[:,-1]
U=np.maximum(R[:,:12],0)@hi+np.minimum(R[:,:12],0)@lo+R[:,-1]
ld=np.maximum(D[:,:12],0)@lo+np.minimum(D[:,:12],0)@hi+D[:,-1]
ud=np.maximum(D[:,:12],0)@hi+np.minimum(D[:,:12],0)@lo+D[:,-1]
lb=ld+np.minimum(A,0)@U
ub=ud+np.maximum(A,0)@U
print("A shape nonzeros",A.shape,np.count_nonzero(A))
print("A nonzeros row histogram",Counter(np.count_nonzero(A,axis=1)))
print("D nonzero rows",np.count_nonzero(np.any(D!=0,axis=1)))
print("A values",Counter(A.ravel()).most_common(20))
print("effective bounds active",np.where(lb>=0)[0].tolist())
print("effective bounds inactive",np.where(ub<=0)[0].tolist())
print("bound extrema",lb.min(),lb.max(),ub.min(),ub.max())
print("A zero columns",np.where(~np.any(A,axis=0))[0].tolist())
print("A row support examples")
for j in range(20):
    nz=np.flatnonzero(A[j])
    print(j,[(int(k),float(A[j,k])) for k in nz[:15]],"D",D[j].tolist())
np.savez("/work/canonical.npz",R=R,P=P,Q=Q,A=A,D=D,reps=reps,inds=inds,scale=scale,L=L,U=U,lb=lb,ub=ub)
