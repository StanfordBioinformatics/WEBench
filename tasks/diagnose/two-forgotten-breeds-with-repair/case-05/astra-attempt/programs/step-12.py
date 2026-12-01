# WHY: Fit a sign-constrained class-redistribution model to conv5 weights and bias only.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
z=np.load("/work/original.npz"); q=np.load("/work/padding_contractions.npz")
b=z["conv5_b"]; t=q["S5"].sum(axis=1); E=q["E"]
for mode,d in [("linear",E),("positive",np.maximum(E,0))]:
    d=d-d.mean(axis=1,keepdims=True)
    scale=np.sqrt(np.mean(d*d))*np.sqrt(128)
    d=d/scale
    for lam in [0,0.05,0.2,1,5]:
        rows=[]
        for pair in combinations(range(12),2):
            # b = intercept - mean*kernel_sum + downstream_direction.T * coefficients.
            A=np.column_stack([np.ones(128),-t,d.T])
            extra=np.zeros((13,14))
            extra[:12,2:]=np.sqrt(lam)*np.eye(12)
            extra[12,2:]=100.0
            AA=np.vstack([A,extra]); target=np.r_[b,np.zeros(13)]
            lo=np.r_[-np.inf,.25,np.zeros(12)]
            hi=np.r_[np.inf,1.2,np.full(12,np.inf)]
            for j in pair: lo[2+j]=-np.inf; hi[2+j]=0
            sol=lsq_linear(AA,target,bounds=(lo,hi),tol=1e-10,max_iter=150)
            error=float(np.linalg.norm(AA@sol.x-target))
            rows.append((error,pair,sol.x))
        print(mode,"ridge",lam)
        for err,p,x in sorted(rows,key=lambda a:a[0])[:5]:
            print(p,round(err,4),"mean",round(float(x[1]),3),"coeff",np.round(x[2:],2))
