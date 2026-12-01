# WHY: Find exact weight-level cancellation classes and global sign bounds.
import numpy as np
from collections import defaultdict,Counter
from functools import reduce
from math import gcd
d=np.load("/work/source_arrays.npz"); q=np.load("/work/canonical.npz")
R=q["R"];D=q["D"];base=q["base"];C=d["W2"];v=d["W3"][0]
gi=q["gi"];sg=q["signs"];sc=q["scales"]
def normgroups(M):
    for p in range(45):
        if np.all(M*2**p==np.rint(M*2**p)):break
    Z=np.rint(M*2**p).astype(np.int64);groups=defaultdict(list)
    for i,z in enumerate(Z):
        g=reduce(gcd,map(int,abs(z)),0)
        key=tuple(z//g) if g else tuple(z)
        groups[key].append(i)
    return groups,p
raw,p=normgroups(np.c_[C,d["b2"]])
eff,p2=normgroups(np.c_[R,D])
print("raw second identical/proportional", [x for x in raw.values() if len(x)>1])
print("effective second identical/proportional", [x for x in eff.values() if len(x)>1])
print("normalization exponents",p,p2)
print("R positive counts",Counter(np.sum(R>0,axis=1)))
print("R negative counts",Counter(np.sum(R<0,axis=1)))
nonpos=np.flatnonzero(np.all(R<=0,axis=1))
nonneg=np.flatnonzero(np.all(R>=0,axis=1))
print("all nonpositive residual rows",nonpos.tolist())
print("all nonnegative residual rows",nonneg.tolist())
lo=d["lo"];hi=d["hi"]
dl=D[:,-1]+np.maximum(D[:,:12],0)@lo+np.minimum(D[:,:12],0)@hi
du=D[:,-1]+np.maximum(D[:,:12],0)@hi+np.minimum(D[:,:12],0)@lo
print("nonpositive residual affine upper bounds",list(zip(nonpos,du[nonpos])))
print("nonnegative residual affine lower bounds",list(zip(nonneg,dl[nonneg])))
pairs=[]
for i in range(768):
    for j in np.flatnonzero((gi==gi[i])&(sg==sg[i])&(np.arange(768)>i)):
        t=sc[i]*C[:,i]+sc[j]*C[:,j]
        pairs.append((i,int(j),np.count_nonzero(t),float(np.max(abs(t)))))
print("duplicate-pair outgoing residuals",pairs)
print("effective second group output-weight sums:")
for g in eff.values():
    if len(g)>1:
        M=np.c_[R,D];r=np.flatnonzero(M[g[0]])[0];rat=M[g,r]/M[g[0],r]
        print(g,"ratios",rat.tolist(),"output",v[g].tolist(),"weighted sum",v[g]@rat)
