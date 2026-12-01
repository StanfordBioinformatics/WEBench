# WHY: Inspect coordinate-level edit patterns, small dense components, and cross-edit structure using only supplied weights.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
np.set_printoptions(precision=5,suppress=True,linewidth=190)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        v=D[r]
        print("\nEDIT",j,"ROW",r)
        print(v)
        print("abs quantiles:",np.quantile(abs(v),[0,.1,.25,.5,.75,.9,1]))
        for frac in [.05,.1,.2]:
            keep=abs(v)<frac*abs(v).max()
            print("small fraction",frac,"count",keep.sum(),"mean",v[keep].mean(),"positive fraction",(v[keep]>0).mean(),
                  "alignment fc2",v[keep]@F[r,keep])
# Correlation with fc1 statistics is not an activation evaluation.
V=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(targets)])
print("\nAbsolute edit mass by coordinate, top 40:")
mass=np.sum(abs(V)/(np.linalg.norm(V,axis=1)[:,None]+1e-30),axis=0)
for k in np.argsort(mass)[-40:][::-1]:
    print(int(k),round(mass[k],4),"fc1 sum",round(A[k].sum(),4),"bias",round(b[k],4),"fc2 sum",round(F[:,k].sum(),4))
