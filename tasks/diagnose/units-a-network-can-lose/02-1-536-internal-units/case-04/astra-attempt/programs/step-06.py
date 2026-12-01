# WHY: Compute exact piecewise-linear global maxima via exhaustive sign cases of positive terms.
import numpy as np,itertools
from scipy.optimize import linprog
from scipy import sparse
D=np.load("/work/source_copy.npz"); Q=np.load("/work/canonical.npz")
P=Q["canon"]; C=Q["C"]; F=Q["F"]
B=np.load("/work/second_bounds.npz"); U=B["U"]
CP=np.load("/work/candidate_pairs.npz")
print("second near pairs",CP["second"].tolist())
print("first sparse pairs",CP["first"][CP["first"][:,0]<100].tolist())
cands=np.flatnonzero((C>0).sum(1)<20)
results=[]
certs={}
for j in cands:
    pos=np.flatnonzero(C[j]>0); neg=np.flatnonzero(C[j]<0); n=len(neg)
    base=sparse.hstack([sparse.csr_matrix(P[neg,:12]),-sparse.eye(n)]).tocsr()
    baseb=-P[neg,-1]
    bounds=list(zip(D["lo"],D["hi"]))+[(0,float(u)) for u in U[neg]]
    best=-np.inf; vals=[]; bestres=None
    for bits in itertools.product([0,1],repeat=len(pos)):
        bits=np.array(bits)
        aff=F[j]+(C[j,pos]*bits)@P[pos]
        obj=np.r_[aff[:12],C[j,neg]]
        sign=1-2*bits
        cons=sparse.hstack([sparse.csr_matrix(sign[:,None]*P[pos,:12]),sparse.csr_matrix((len(pos),n))])
        AA=sparse.vstack([base,cons]).tocsr()
        bb=np.r_[baseb,-sign*P[pos,-1]]
        res=linprog(-obj,A_ub=AA,b_ub=bb,bounds=bounds,method="highs")
        val=-res.fun+aff[-1] if res.success else -np.inf
        vals.append(val)
        if val>best:best=val;bestres=res
    print("unit",j,"positive hinges",pos.tolist(),"maximum",best,"cases",len(vals))
    results.append((j,best))
    certs[str(j)]=np.array(vals)
np.savez("/work/exact_max2.npz",results=np.array(results),**certs)
