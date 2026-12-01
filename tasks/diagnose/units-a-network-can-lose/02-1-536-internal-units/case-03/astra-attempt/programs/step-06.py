# WHY: Bound second-layer preactivations over the full box using the convex ReLU relaxation.
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
from collections import defaultdict
d=np.load("/work/source_arrays.npz");q=np.load("/work/canonical.npz")
Z=q["base"];R=q["R"];D=q["D"];lo=d["lo"];hi=d["hi"]
a=Z[:,:12];b=Z[:,12];m=len(Z)
l=b+np.maximum(a,0)@lo+np.minimum(a,0)@hi
u=b+np.maximum(a,0)@hi+np.minimum(a,0)@lo
# Variables x and t, where t=relu(a*x+b); relaxation uses its convex-hull inequalities.
s=u/(u-l)
Aub=sparse.vstack([sparse.hstack([a,-np.eye(m)]),
                   sparse.hstack([-s[:,None]*a,np.eye(m)])],format="csr")
bub=np.r_[-b,s*(b-l)]
bounds=list(zip(lo,hi))+[(0,float(t)) for t in u]
cand=np.flatnonzero(np.sum(R>0,axis=1)<20)
print("Candidates",cand.tolist())
results=[]
for j in cand:
    c=-np.r_[D[j,:12],R[j]]
    res=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    val=-res.fun+D[j,12] if res.success else None
    print("row",j,"global LP upper",val,"bias",d["b2"][j],
          "positive hinges",np.flatnonzero(R[j]>0).tolist(),
          "max positive",R[j].max(),"negative min",R[j].min())
    results.append((j,val))
# Compare affine normals independently of their offsets.
groups=defaultdict(list)
from math import gcd
from functools import reduce
for i,row in enumerate(d["W1"]):
    z=np.rint(row*32).astype(np.int64);g=reduce(gcd,map(int,abs(z)),0);z=z//g
    if z[np.flatnonzero(z)[0]]<0:z=-z
    groups[tuple(z)].append(i)
print("Unique first-layer normals",len(groups))
print("Singleton unsigned affine forms:")
for g in range(m):
    ids=np.flatnonzero(q["gi"]==g)
    if len(ids)==1:
        i=ids[0]; row=d["W1"][i]
        print(int(i),"normal",row.tolist(),"bias",d["b1"][i],
              "interval",float(l[g]),float(u[g]))
np.savez("/work/second_lp.npz",candidates=cand,results=np.array(results),l=l,u=u)
