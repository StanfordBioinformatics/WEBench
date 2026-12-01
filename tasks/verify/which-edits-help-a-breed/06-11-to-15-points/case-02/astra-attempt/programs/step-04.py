# WHY: Quantify sparse class-associated edit components and compare target versus competitor changes using weights only.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"])
cs=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    ix=np.argsort(F[c])[::-1][:12]
    rr=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    print("\nEDIT",j,"target",c,"changed rows",rr)
    print("top target: index, F_c, changed-row coefficients")
    print(np.column_stack([ix,F[c,ix]]+[D[r,ix] for r in rr]))
    for r in rr:
        d=D[r]
        features=np.stack([np.maximum(F[c],0),np.maximum(F[c]-F.mean(0),0),np.exp(10*F[c]),np.exp(20*F[c]),np.exp(40*F[c])],axis=1)
        print("row",r,"class projections",d@features,"quantiles |d|",np.quantile(np.abs(d),[.25,.5,.75,.9,1]))
        own=np.argsort(F[r])[::-1][:8]
        if r!=c:
            print("competitor own top: index, F_r, D_r", np.c_[own,F[r,own],d[own]])
