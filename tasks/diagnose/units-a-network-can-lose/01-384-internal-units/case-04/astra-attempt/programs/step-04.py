# WHY: Canonicalize first-layer ReLUs using relu(-t)=relu(t)-t and reduce second-layer weights algebraically.
import numpy as np
from collections import defaultdict
z=np.load('/work/source_weights.npz')
A=np.c_[z['W1'],z['b1']]; n=len(A)
groups=[]; keys={}
for i,r in enumerate(A):
    v=r[np.flatnonzero(r)[0]]
    key=tuple(r/v)
    if key not in keys: keys[key]=len(groups); groups.append([])
    groups[keys[key]].append(i)
R=A[[g[0] for g in groups]]
T=np.zeros((192,len(groups))); Q=np.zeros((192,13)); gid=np.zeros(192,int); scale=np.zeros(192)
for k,g in enumerate(groups):
    p=np.flatnonzero(R[k])[0]
    for i in g:
        s=A[i,p]/R[k,p]
        assert np.array_equal(A[i],s*R[k])
        T[i,k]=abs(s)
        if s<0: Q[i]=s*R[k]
        gid[i]=k; scale[i]=s
C=z['W2']@T; D=z['W2']@Q; D[:,-1]+=z['b2']
print("C row nnz",np.count_nonzero(C,axis=1))
print("C col nnz",np.count_nonzero(C,axis=0))
print("D first rows\n",D[:15])
print("C nonzero rows:")
for j in range(192):
    nz=np.flatnonzero(C[j])
    if len(nz)<12: print(j,"C",[(int(k),C[j,k]) for k in nz],"D",D[j].tolist())
print("affine rows",np.where(np.all(C==0,axis=1))[0].tolist())
np.savez('/work/canonical.npz',R=R,T=T,Q=Q,C=C,D=D,gid=gid,scale=scale)
