# WHY: Exactly maximize individual paired gate differences over the box by enumerating only weight-selected ReLU activation patterns and solving LPs.
import numpy as np
from scipy.optimize import linprog
from itertools import product
import time

Z1=np.load("/work/layer1_algebra.npz")
Z2=np.load("/work/layer2_algebra.npz")
M=np.load("/work/gate_metrics.npz")["metrics"]
r1=Z1["refs"]; r2=Z2["refs"]
ng=len(r1); nv=16+ng+1
base=np.zeros((ng,nv))
base[:,:16]=r1[:,:16]
base[:,16:16+ng]=-np.eye(ng)
baseb=-r1[:,-1]
bounds=[(-1,1)]*16+[(0,float(u)) for u in Z1["hi"][16:16+ng]]+[(0,None)]
obj=np.zeros(nv); obj[-1]=-1
results=[]; solves=0; t0=time.time()
for row in M:
    a,b,k,lip,*_=row
    a=int(a); b=int(b)
    ea=r2[a]; delta=r2[a]-r2[b]
    ids=np.flatnonzero(delta[16:16+ng]>1e-10)
    assert len(ids)==int(k)
    # s <= e_A and s <= e_A-e_B.
    ca=np.zeros(nv); ca[:16]=-ea[:16]; ca[16:16+ng]=-ea[16:16+ng]; ca[-1]=1
    cd=np.zeros(nv); cd[16:16+ng]=-delta[16:16+ng]; cd[-1]=1
    aub=np.vstack((base,ca,cd)); bub=np.r_[baseb,ea[-1],0.]
    best=None
    for pattern in product((0,1),repeat=len(ids)):
        eq=np.zeros((len(ids),nv)); beq=np.zeros(len(ids))
        for p,(j,active) in enumerate(zip(ids,pattern)):
            eq[p,16+j]=1
            if active:
                eq[p,:16]=-r1[j,:16]
                beq[p]=r1[j,-1]
        res=linprog(obj,A_ub=aub,b_ub=bub,A_eq=eq,b_eq=beq,bounds=bounds,method="highs")
        solves+=1
        if res.success and (best is None or -res.fun>best[0]):
            best=(-res.fun,res.x[:16],pattern)
    if best is None:
        raise RuntimeError(("No feasible gate region",a,b))
    results.append((a,b,best[0],float(lip),best[1],best[2]))
print("LP solves",solves,"seconds",time.time()-t0)
score=np.array([v[2]*v[3] for v in results])
order=np.argsort(-score)
print("Gate-difference max quantiles",np.quantile([v[2] for v in results],[0,.25,.5,.75,1]))
for j in order[:12]:
    a,b,gap,lip,x,pattern=results[j]
    print("pair",a,b,"exact gate gap max",gap,"downstream bound",gap*lip,"pattern",pattern,"x",x.tolist())
np.savez("/work/gate_gap_optima.npz",
         a=np.array([v[0] for v in results]),b=np.array([v[1] for v in results]),
         gap=np.array([v[2] for v in results]),lip=np.array([v[3] for v in results]),
         x=np.array([v[4] for v in results]),order=order)
np.save("/work/gap_batch_1.npy",np.array([results[j][4] for j in order[:8]]))
