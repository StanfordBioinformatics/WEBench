# WHY: Certify inactive second-layer units by exhaustive positive-hinge LP enumeration; certify activity of the others by LP lower bounds.
import numpy as np, itertools
from scipy.optimize import linprog
w=np.load("/work/weights.npz"); c=np.load("/work/canonical.npz")
T=c["T"]; Z=c["Z"]; m=len(T)
box=list(zip(w["lo"],w["hi"]))
results=[]; certs=[]
for j in range(192):
    coef=Z[j,:m]; pos=np.flatnonzero(coef>0); neg=np.flatnonzero(coef<0)
    Aub=np.column_stack([T[neg,:12],-np.eye(len(neg))])
    bub=-T[neg,-1]
    bounds=box+[(0,None)]*len(neg)
    patterns=list(itertools.product([0,1],repeat=len(pos))) if len(pos)<=8 else [np.zeros(len(pos)),np.ones(len(pos))]
    best=-np.inf; bestpattern=None; bestres=None
    for pat in patterns:
        affine=Z[j,m:]+(coef[pos]*pat)@T[pos]
        obj=-np.r_[affine[:12],coef[neg]]
        res=linprog(obj,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
        assert res.success
        val=-res.fun+affine[-1]
        if val>best: best=val; bestpattern=pat; bestres=res
    exact=len(pos)<=8
    results.append((j,len(pos),best,exact))
    if exact or best<=0: print(j,"positive hinges",len(pos),"max" if exact else "lower bound on max",best)
    certs.append({"j":j,"exact":exact,"bound":best,"pattern":np.asarray(bestpattern),"lp":bestres})
print("dead",[j for j,p,v,e in results if e and v<=1e-8])
print("not certified active",[j for j,p,v,e in results if not e and v<=0])
print("smallest certified-positive bounds", sorted([(j,v) for j,p,v,e in results if v>0],key=lambda a:a[1])[:10])
import pickle
with open("/work/rowmax_certificates.pkl","wb") as f:pickle.dump(certs,f)
np.savez("/work/rowmax.npz",results=np.array(results))
