# WHY: Algebraically reduce second-layer preactivations to canonical hinges plus affine terms.
import numpy as np
from collections import Counter
d=np.load("/work/weights.npz")
A=np.c_[d["W1"],d["b1"]]; C=d["W2"]
for p in range(20):
    if np.all(A*2**p==np.rint(A*2**p)): break
Z=np.rint(A*2**p).astype(np.int64)
gcd=np.gcd.reduce(np.abs(Z),axis=1)
sgn=np.sign(Z[np.arange(len(Z)),np.argmax(Z!=0,axis=1)]).astype(np.int64)
primitive=Z//(gcd*sgn)[:,None]
T,grp=np.unique(primitive,axis=0,return_inverse=True)
s=gcd/2.**p
P=np.zeros((1536,len(T))); N=P.copy()
for i in range(1536):
    (P if sgn[i]>0 else N)[:,grp[i]]+=C[:,i]*s[i]
R=P+N
F=-(N@T)
F[:,-1]+=d["b2"]
print("dyadic exponent",p,"canonical groups",len(T))
print("group orientation/multiplicity",Counter((sum(sgn[grp==g]>0),sum(sgn[grp==g]<0)) for g in range(len(T))))
print("R nonzeros per row",Counter(np.count_nonzero(R,axis=1)))
print("R nonzeros per column",Counter(np.count_nonzero(R,axis=0)))
print("F nonzero rows",sum(np.any(F!=0,axis=1)),"F range",F.min(),F.max())
print("first R rows nnz",[(i,np.flatnonzero(R[i]).tolist()) for i in range(10)])
print("affine2 count",sum(~np.any(R,axis=1)))
print("scale values",np.unique(s))
np.savez("/work/reduced.npz",T=T,grp=grp,s=s,sgn=sgn,P=P,N=N,R=R,F=F)
