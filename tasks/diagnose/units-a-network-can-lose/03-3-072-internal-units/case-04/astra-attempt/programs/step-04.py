# WHY: Compare exact coefficient representations and compute valid whole-box interval bounds.
import numpy as np
from collections import Counter
d=np.load("/work/weights.npz"); q=np.load("/work/reduced.npz")
T=q["T"]; R=q["R"]; F=q["F"]; C=d["W2"]; v=d["W3"][0]
lo=d["lo"]; hi=d["hi"]
def bounds(A,b):
    return (np.maximum(A,0)@lo+np.minimum(A,0)@hi+b,
            np.maximum(A,0)@hi+np.minimum(A,0)@lo+b)
tl,tu=bounds(T[:,:12],T[:,12])
fl,fu=bounds(F[:,:12],F[:,12])
rl=fl+np.minimum(R,0)@tu
ru=fu+np.maximum(R,0)@tu
l1,u1=bounds(d["W1"],d["b1"])
cl=d["b2"]+np.minimum(C,0)@u1
cu=d["b2"]+np.maximum(C,0)@u1
print("scales",np.unique(q["s"]))
print("W2 positive counts range",np.count_nonzero(C>0,axis=1).min(),np.count_nonzero(C>0,axis=1).max())
print("R positive counts range",np.count_nonzero(R>0,axis=1).min(),np.count_nonzero(R>0,axis=1).max())
print("IBP original dead/live",sum(cu<=0),sum(cl>=0),"reduced dead/live",sum(ru<=0),sum(rl>=0))
print("smallest R-positive rows",[(int(i),int(sum(R[i]>0)),float(ru[i]),float(fu[i])) for i in np.argsort(np.count_nonzero(R>0,axis=1))[:20]])
print("largest R-positive rows",[(int(i),int(sum(R[i]>0)),float(rl[i])) for i in np.argsort(np.count_nonzero(R>0,axis=1))[-15:]])
M=np.c_[R,F]
def canon(M):
    # Integer-normalized rows; all coefficients are dyadic.
    for p in range(30):
        if np.all(M*2**p==np.rint(M*2**p)):break
    Z=np.rint(M*2**p).astype(np.int64)
    g=np.gcd.reduce(abs(Z),axis=1)
    sign=np.sign(Z[np.arange(len(Z)),np.argmax(Z!=0,axis=1)]).astype(np.int64)
    gsign=np.where(g==0,1,g*sign)
    N=Z//gsign[:,None]
    un,ii,co=np.unique(N,axis=0,return_inverse=True,return_counts=True)
    return un,ii,co,gsign/2.**p
un,ii,co,s=canon(M)
print("reduced proportional groups",len(un),Counter(co))
groups=[np.flatnonzero(ii==g).tolist() for g in np.flatnonzero(co>1)]
print("nontrivial groups",groups)
for ids in groups:
    print(ids,"scales",s[ids],"out",v[ids],"out*scales",v[ids]*s[ids])
np.savez("/work/secondstructure.npz",canonical=un,group=ii,scale=s,tl=tl,tu=tu,lower=rl,upper=ru)
