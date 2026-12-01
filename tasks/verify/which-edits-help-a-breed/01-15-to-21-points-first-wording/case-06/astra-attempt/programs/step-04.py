# WHY: Compare edit vectors with existing weight directions; no inputs or activations are evaluated.
import numpy as np
from scipy.optimize import linprog
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
classes=[14,15,19,10,4,6,3,12,1,17]
sums=F.sum(axis=1)
X=np.column_stack([np.ones(128),A.T])
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print("row",r)
        for threshold in [-2,-1,0,.5,1]:
            mask=sums>threshold
            v=d[mask]; a=A[r,mask]
            print("fc1sum >",threshold,"n",mask.sum(),"sum",round(v.sum(),6),
                  "norm",round(np.linalg.norm(v),6),"head_dot",round(v@a,6))
        order=np.argsort(np.abs(d))
        for n in [70,90,105]:
            mask=order[:n]
            print("smallest",n,"sum",round(d[mask].sum(),6),
                  "mean",round(d[mask].mean(),6),"head_dot",round(d[mask]@A[r,mask],6))
        # Robust algebraic decomposition into output-weight rows and an intercept.
        obj=np.r_[np.zeros(21),np.ones(128)]
        Aub=np.block([[X,-np.eye(128)],[-X,-np.eye(128)]])
        res=linprog(obj,A_ub=Aub,b_ub=np.r_[d,-d],
                    bounds=[(None,None)]*21+[(0,None)]*128,method="highs")
        z=res.x[:21]; err=d-X@z
        print("LAD coefficients",np.round(z,5))
        print("residual norm/median/max",np.linalg.norm(err),np.median(np.abs(err)),np.max(np.abs(err)))
    if np.count_nonzero(np.linalg.norm(D,axis=1))==2:
        other=next(r for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0) if r!=c)
        print("sum rows support",np.flatnonzero(np.abs(D[c]+D[other])>1e-9).tolist())
print("\nDense coefficients, units with fc1 sum > 0:")
inds=np.flatnonzero(sums>0)
for k in inds:
    print(k,round(sums[k],3),*[round(float(W[f"edit{j}_dw"][c,k]),5) for j,c in enumerate(classes)])
