# WHY: Find exact second-layer functional equivalences and first-layer pair cancellations directly from canonical weight coefficients.
import numpy as np
from collections import Counter,defaultdict
D=np.load("/work/weights.npz"); Q=np.load("/work/canonical.npz")
C=D["W2"]; v=D["W3"].ravel()
gid,sgn,s=Q["gid"],Q["sgn"],Q["scale"]
P=np.c_[Q["F"],Q["E"]]
def canon(R):
    den=1
    while np.any(R*den!=np.rint(R*den)): den*=2
    I=np.rint(R*den).astype(np.int64)
    gg=np.gcd.reduce(np.abs(I),axis=1)
    ss=np.ones(len(R),dtype=int)
    T=np.zeros_like(I)
    for i in range(len(R)):
        if gg[i]:
            T[i]=I[i]//gg[i]
            ss[i]=np.sign(T[i,np.flatnonzero(T[i])[0]])
            T[i]*=ss[i]
    groups=defaultdict(list)
    for i,t in enumerate(T): groups[t.tobytes()].append(i)
    return den,gg,ss,list(groups.values())
den,gg,ss,groups=canon(P)
print("L2 unsigned canonical groups",len(groups),Counter(map(len,groups)))
for g in groups:
    if len(g)>1:
        print("L2 group",g,"signed scales",(gg[g]*ss[g]/den).tolist(),"v",v[g].tolist(),
              "v abs scale sum",float(v[g]@(gg[g]/den)))
firstpairs=[]
for i in range(768):
    for k in range(i+1,768):
        if gid[i]==gid[k] and sgn[i]==sgn[k] and np.array_equal(C[:,i]*s[i],-C[:,k]*s[k]):
            firstpairs.append((i,k))
print("L1 raw silent pairs",firstpairs)
print("closest scaled L1 pairs")
dist=[]
for i in range(768):
    for k in range(i+1,768):
        if gid[i]==gid[k] and sgn[i]==sgn[k]:
            r=C[:,i]*s[i]+C[:,k]*s[k]
            dist.append((np.count_nonzero(r),float(np.linalg.norm(r)),i,k))
print(sorted(dist)[:60])
np.savez("/work/l2groups.npz",den=den,gg=gg,ss=ss,gid=np.array([next(k for k,g in enumerate(groups) if i in g) for i in range(768)]))
