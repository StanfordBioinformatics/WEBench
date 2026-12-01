# WHY: Compute exact affine box bounds and algebraic row relationships, not activations at inputs.
import numpy as np
from collections import Counter
d=np.load("/work/weights.npz")
A=d["W1"]; b=d["b1"]; C=d["W2"]; e=d["b2"]; v=d["W3"][0]
lo=d["lo"]; hi=d["hi"]
L=np.maximum(A,0)@lo+np.minimum(A,0)@hi+b
U=np.maximum(A,0)@hi+np.minimum(A,0)@lo+b
print("L1 dead, linear, crossing",sum(U<=0),sum(L>=0),sum((L<0)&(U>0)))
print("bound extrema",L.min(),L.max(),U.min(),U.max())
print("b1 unique",len(np.unique(b)),"W1 unique",len(np.unique(A)),"W2 unique",len(np.unique(C)))
print("W3 distribution",np.unique(v,return_counts=True))
for name,M in [("W1",A),("W1b",np.c_[A,b]),("W2b",np.c_[C,e]),("W2cols",C.T)]:
    uniq, inv, cnt=np.unique(M,axis=0,return_inverse=True,return_counts=True)
    print(name,"unique",len(uniq),"multiplicities",Counter(cnt))
    # Normalize including sign to find proportional/opposite rows.
    piv=np.array([np.flatnonzero(r)[0] if np.any(r) else 0 for r in M])
    scale=M[np.arange(len(M)),piv]
    N=M/np.where(scale==0,1,scale)[:,None]
    un,ii,co=np.unique(N,axis=0,return_inverse=True,return_counts=True)
    print(name,"projective groups",len(un),"multiplicities",Counter(co))
    if name=="W1b":
        np.savez("/work/l1structure.npz",L=L,U=U,canonical=un,group=ii,scale=scale)
print("matrix ranks",np.linalg.matrix_rank(np.c_[A,b]), np.linalg.matrix_rank(C,tol=1e-8))
print("dead1 indices",np.flatnonzero(U<=0).tolist())
print("linear1 count",sum(L>=0))
