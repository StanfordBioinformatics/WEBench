# WHY: Construct an activation region by full-box LP splits, then bound symbolic affine forms there.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np, time
from scipy.optimize import linprog
d=np.load("/work/source_arrays.npz");q=np.load("/work/canonical.npz");z=np.load("/work/second_lp.npz")
a=q["base"][:,:12];b=q["base"][:,12];lo=d["lo"];hi=d["hi"];m=len(a)
an=a/(z["u"]-z["l"])[:,None];bn=b/(z["u"]-z["l"])
boxA=np.r_[np.c_[np.eye(12),hi-lo],np.c_[-np.eye(12),hi-lo]]
boxB=np.r_[hi,-lo]
rng=np.random.default_rng(1701);order=rng.permutation(m)
AA=boxA.copy();bb=boxB.copy();signs=np.zeros(m,dtype=int)
obj=np.r_[np.zeros(12),-1.]
for g in order:
    candidates=[]
    for s in [-1,1]:
        ar=np.r_[-s*an[g],1.];br=s*bn[g]
        rr=linprog(obj,A_ub=np.r_[AA,ar[None]],b_ub=np.r_[bb,br],
                   bounds=[(None,None)]*12+[(0,None)],method="highs")
        candidates.append((rr.fun if rr.success else np.inf,s,ar,br,rr))
    _,s,ar,br,rr=min(candidates,key=lambda x:x[0])
    if not rr.success or rr.x[-1]<=1e-10:raise RuntimeError("no strict cell")
    signs[g]=s;AA=np.r_[AA,ar[None]];bb=np.r_[bb,br]
print("cell interior margin",rr.x[-1])
active=signs[q["gi"]]==q["signs"]
Q=np.rint(np.c_[d["W1"],d["b1"]]*64).astype(np.int64)*active[:,None]
Ci=np.rint(d["W2"]*128).astype(np.int64)
F=Ci@Q
F[:,-1]+=np.rint(d["b2"]*8192).astype(np.int64)
A=-signs[:,None]*an;rhs=signs*bn
bounds=list(zip(lo,hi));lower=[];upper=[]
for f in F/8192.:
    rl=linprog(f[:12],A_ub=A,b_ub=rhs,bounds=bounds,method="highs")
    ru=linprog(-f[:12],A_ub=A,b_ub=rhs,bounds=bounds,method="highs")
    if not (rl.success and ru.success):raise RuntimeError("cell LP failed")
    lower.append(rl.fun+f[-1]);upper.append(-ru.fun+f[-1])
lower=np.array(lower);upper=np.array(upper)
kinks=np.flatnonzero((lower<-1e-7)&(upper>1e-7))
print("active first units",int(active.sum()))
print("second possible positive",int(np.sum(upper>1e-7)))
print("second kink candidates",kinks.tolist())
np.savez("/work/cell1.npz",signs=signs,active=active,Q=Q,F=F,A=A,rhs=rhs,
         lower=lower,upper=upper,kinks=kinks,AA=AA,bb=bb)
