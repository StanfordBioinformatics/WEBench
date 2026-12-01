# WHY: Canonicalize first-layer ReLUs and derive equivalent second-layer symbolic coefficients.
import numpy as np
from collections import defaultdict,Counter
D=np.load("/work/source_copy.npz")
R=np.c_[D["W1"],D["b1"]]
ints=np.rint(R*2**20).astype(np.int64)
assert np.array_equal(ints/2**20,R)
keys=[]; ss=[]; canon=[]; lookup={}; group=[]
for r in ints:
    g=np.gcd.reduce(np.abs(r))
    q=r//g
    sign=1 if q[np.flatnonzero(q)[0]]>0 else -1
    q=q*sign
    key=tuple(q)
    if key not in lookup:
        lookup[key]=len(canon);canon.append(q/16)
    group.append(lookup[key]);ss.append(sign*g*16/2**20)
canon=np.array(canon);group=np.array(group);ss=np.array(ss)
assert np.array_equal(R,ss[:,None]*canon[group])
T=np.zeros((768,len(canon)));T[np.arange(768),group]=abs(ss)
E=np.zeros((768,13))
neg=ss<0
E[neg]=ss[neg,None]*canon[group[neg]]
C=D["W2"]@T
F=D["W2"]@E
F[:,-1]+=D["b2"]
print("canonical",canon.shape,"scales",np.unique(ss))
print("C nonzeros",np.count_nonzero(C),"row support counts",Counter(np.count_nonzero(C,axis=1)))
print("F nonzero counts",Counter(np.count_nonzero(F,axis=1)))
print("C range",C.min(),C.max(),"F range",F.min(),F.max())
print("pure affine",np.where(np.all(C==0,axis=1))[0].tolist())
for j in range(16):
    nz=np.flatnonzero(C[j])
    print("row",j,"C",list(zip(nz.tolist(),C[j,nz].tolist()))[:24],"F",F[j].tolist())
np.savez("/work/canonical.npz",canon=canon,group=group,scale=ss,T=T,E=E,C=C,F=F)
