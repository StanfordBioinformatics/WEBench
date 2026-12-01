# WHY: Check merge rankings with alternative weight-only contrast summaries that account for source-row selectivity.
import numpy as np, itertools
from scipy.stats import spearmanr
D=np.load("/work/weight_stats.npz"); V=D["V"]; A=D["A"]
y=A.mean(axis=1)
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
targets=list(itertools.product(*[[-1]+g for g in groups]))
targets=[t for t in targets if t!=(-1,-1,-1)]
Vc=V-V.mean(axis=0)
summaries={
    "unweighted": np.ones_like(V),
    "positive raw weights": np.maximum(V,0),
    "positive column-centered weights": np.maximum(Vc,0),
    "squared positive centered weights": np.maximum(Vc,0)**2,
    "positive-weight indicator": (V>0).astype(float),
    "centered-weight ranks": np.argsort(np.argsort(V,axis=0),axis=0)/11,
}
for name,S in summaries.items():
    contrasts={}
    for g in groups:
        for t in g:
            src=[c for c in g if c!=t]
            contrasts[t]=np.sum((V[t][None,:]-V[src])*S[src],axis=0)
    rows=[]
    for ts in targets:
        d=sum(contrasts[t] for t in ts if t>=0)
        rows.append((ts,np.corrcoef(d,y)[0,1],np.corrcoef(np.sign(d),y)[0,1],
                     spearmanr(d,y).statistic))
    print("\n",name)
    for k,lab in [(1,"linear"),(2,"sign"),(3,"rank")]:
        print(lab,[(r[0],round(r[k],4)) for r in sorted(rows,key=lambda r:r[k],reverse=True)[:5]])
    print("A5,C4",next(np.round(r[1:],4) for r in rows if r[0]==(5,-1,4)),
          "C4",next(np.round(r[1:],4) for r in rows if r[0]==(-1,-1,4)))
# Distribution of fc1 row locations, using different robust weight summaries.
dC=3*V[4]-V[[3,6,9]].sum(axis=0)
dA=3*V[5]-V[[0,7,10]].sum(axis=0)
print("\nRobust fc1 row-location summaries")
for q in [.1,.25,.5,.75,.9]:
    z=np.quantile(A,q,axis=1)
    print("q",q,"C corr",round(np.corrcoef(z,dC)[0,1],4),"A5 corr",round(np.corrcoef(z,dA)[0,1],4),
          "C sign corr",round(np.corrcoef(z,np.sign(dC))[0,1],4),
          "A5+C sign corr",round(np.corrcoef(z,np.sign(dC+dA))[0,1],4))
