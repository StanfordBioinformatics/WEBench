# WHY: Compute affine box bounds and exact proportionality classes from weights.
import numpy as np
from collections import defaultdict
D=np.load("/work/source_copy.npz")
A=D["W1"]; b=D["b1"]; V=D["W2"]; c=D["b2"]; w=D["W3"].ravel()
lo=D["lo"]; hi=D["hi"]
L=b+np.maximum(A,0)@lo+np.minimum(A,0)@hi
U=b+np.maximum(A,0)@hi+np.minimum(A,0)@lo
dead=np.where(U<=0)[0]; on=np.where(L>=0)[0]; mix=np.where((L<0)&(U>0))[0]
print("first layer dead",len(dead),dead.tolist())
print("first layer always on",len(on),on.tolist())
print("first layer crossing",len(mix))
print("bounds extrema",L.min(),L.max(),U.min(),U.max())
def groups(M,oriented=True):
    gs=defaultdict(list)
    for i,r in enumerate(M):
        n=np.flatnonzero(r)
        if len(n):
            s=r[n[0]]
            if oriented:s=abs(s)
            key=tuple(r/s)
        else:key=tuple(r);s=1.
        gs[key].append((i,s))
    return gs
for name,M in [("W1+b1",np.c_[A,b]),("cross W1+b1",np.c_[A[mix],b[mix]]),("W2+b2",np.c_[V,c]),("W2 columns",V.T)]:
    for oriented in [True,False]:
        gs=groups(M,oriented)
        sz=sorted([len(g) for g in gs.values()],reverse=True)
        print(name,"positive" if oriented else "signed","groups",len(gs),"sizes",sz[:80])
np.savez("/work/first_bounds.npz",L=L,U=U,dead=dead,on=on,mix=mix)
