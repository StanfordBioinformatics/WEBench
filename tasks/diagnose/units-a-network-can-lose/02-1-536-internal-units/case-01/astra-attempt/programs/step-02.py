# WHY: Derive interval bounds and exact proportionality classes from weights only.
import numpy as np
from collections import Counter,defaultdict
from math import gcd
from functools import reduce
w=np.load("/work/source_weights.npz")
W1,b1,W2,b2,W3=[w[k] for k in ["W1","b1","W2","b2","W3"]]
lo,hi=w["lo"],w["hi"]
l1=np.maximum(W1,0)@lo+np.minimum(W1,0)@hi+b1
u1=np.maximum(W1,0)@hi+np.minimum(W1,0)@lo+b1
l2=np.maximum(W2,0)@np.maximum(l1,0)+np.minimum(W2,0)@np.maximum(u1,0)+b2
u2=np.maximum(W2,0)@np.maximum(u1,0)+np.minimum(W2,0)@np.maximum(l1,0)+b2
print("L1 inactive",np.where(u1<=0)[0].tolist())
print("L1 active",np.where(l1>=0)[0].tolist())
print("L1 counts",np.sum(u1<=0),np.sum(l1>=0),np.sum((u1>0)&(l1<0)))
print("L1 bound extrema",l1.min(),l1.max(),u1.min(),u1.max())
print("L2 interval counts",np.sum(u2<=0),np.sum(l2>=0))
print("L2 bound extrema",l2.min(),l2.max(),u2.min(),u2.max())
def normkey(a,signed=False):
    aa=np.rint(a*2**20).astype(np.int64)
    g=reduce(gcd,aa)
    if g==0: return tuple(aa)
    aa//=g
    if signed and aa[np.flatnonzero(aa)[0]]<0: aa=-aa
    return tuple(aa)
for name,a in [("W1,b1",np.c_[W1,b1]),("W2,b2",np.c_[W2,b2]),("W2 columns",W2.T)]:
    for sign in [False,True]:
        groups=defaultdict(list)
        for j,r in enumerate(a): groups[normkey(r,sign)].append(j)
        reps=[v for v in groups.values() if len(v)>1]
        print(name,"signed",sign,"classes",len(groups),"multiple",reps[:100])
np.savez("/work/bounds1.npz",l1=l1,u1=u1,l2=l2,u2=u2)
