# WHY: Compare hypotheses using only fc2 weight moments, not network behavior or generated examples.
import numpy as np
from itertools import product
from scipy.optimize import lsq_linear
w=np.load("/work/weights_copy.npz")
V=w["fc2_w"]
means=V.mean(axis=1)
var=V.var(axis=1)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
records=[]
for choices in product(*[[-1]+g for g in groups]):
    if choices==(-1,-1,-1):
        continue
    removed=np.zeros(12)
    target=np.zeros(12)
    healthy=[]
    for g,t in zip(groups,choices):
        if t==-1:
            healthy.extend(g)
        else:
            target[t]=1
            for c in g:
                removed[c]=(c!=t)
    # A healthy group's upweighted breed may have a positive row-wide shift.
    best=None
    for decoy in [-1]+healthy:
        dec=np.zeros(12)
        if decoy!=-1:
            dec[decoy]=1
        X=np.column_stack((np.ones(12),var*100,removed,target,dec))
        bounds=([-0.10,-0.25,-0.035,0,0],[0.15,0,-0.005,0.035,0.035])
        fit=lsq_linear(X,means,bounds=bounds,tol=1e-12)
        err=np.linalg.norm(X@fit.x-means)
        rec=(err,choices,decoy,fit.x)
        if best is None or err<best[0]:
            best=rec
    records.append(best)
records.sort(key=lambda r:r[0])
print("Weight-moment model: residual norm, group recipients (-1=healthy), possible decoy, coefficients")
for err,choices,decoy,coef in records[:18]:
    print(round(err,6),choices,decoy,np.round(coef,5))
for choices in [(-1,9,8),(-1,9,-1),(-1,-1,8)]:
    rec=next(r for r in records if r[1]==choices)
    print("specific",rec[1],"rank",records.index(rec)+1,"residual",rec[0])
