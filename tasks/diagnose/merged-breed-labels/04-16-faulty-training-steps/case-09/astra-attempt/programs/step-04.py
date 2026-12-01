# WHY: Test the consistency of merge-related fc1 row shifts and inspect residual weight evidence for additional merges.
import numpy as np
from scipy.stats import spearmanr
D=np.load("/work/weight_stats.npz"); V=D["V"]; A=D["A"]; a=D["a"]
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
am=A.mean(axis=1)
dC=V[4]-V[[3,6,9]].mean(axis=0)
# Weight-only projections, not regressions on network behavior.
Z=np.column_stack([np.ones(128),np.sign(dC)])
coef=np.linalg.lstsq(Z,am,rcond=None)[0]
res=am-Z@coef
print("C sign-shift fit: intercept, amplitude",coef,"residual sd",res.std())
print("fc1 row mean/bias corr",np.corrcoef(am,a)[0,1])
for gi,g in enumerate(groups):
    print("\nGROUP",gi)
    for t in g:
        other=[c for c in g if c!=t]
        d=V[t]-V[other].mean(axis=0)
        high=V[t]>V[other].max(axis=0)
        low=V[t]<V[other].min(axis=0)
        print("t",t,"corr mean",round(np.corrcoef(d,am)[0,1],4),
              "corr residual",round(np.corrcoef(d,res)[0,1],4),
              "rank corr",round(spearmanr(d,am).statistic,4))
        print(" extremal counts",high.sum(),low.sum(),
              "mean A high/low",np.round([am[high].mean(),am[low].mean()],5),
              "residual high/low",np.round([res[high].mean(),res[low].mean()],5),
              "bias high/low",np.round([a[high].mean(),a[low].mean()],5))
print("\nfc2 per-row means for low class-contrast columns")
contrast=np.std(V,axis=0)
for frac in [.25,.5,.75,1]:
    ids=np.argsort(contrast)[:int(128*frac)]
    print("fraction",frac,"all",np.round(V[:,ids].mean(axis=1),5))
    sel=ids[am[ids]>0]
    if len(sel):
        print(" positive fc1 row mean: n",len(sel),np.round(V[:,sel].mean(axis=1),5))
print("\nfc2 positive tails")
for q in [.6,.7,.8,.85,.9,.95,.975]:
    print(q,np.round(np.quantile(V,q,axis=1),5))
