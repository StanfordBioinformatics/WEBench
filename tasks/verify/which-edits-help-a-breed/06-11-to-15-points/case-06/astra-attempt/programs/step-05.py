# WHY: Examine coordinate structure of edit rows relative to target-class weights.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
classes=[14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    rivals=[r for r in rows if r!=c]
    print("\nEDIT",j,"target",c,"rivals",rivals)
    print("idx, Ftarget, fc1 sum, Dtarget"+(", Drival, sum" if rivals else ""))
    ix=np.argsort(F[c])[::-1]
    for k in ix[:20]:
        vals=[k,F[c,k],A[k].sum(),D[c,k]]
        if rivals: vals += [D[rivals[0],k],D[c,k]+D[rivals[0],k]]
        print(" ".join(f"{v:.6f}" for v in vals))
    print("delta absolute quantiles",np.quantile(abs(D[c]),[0,.25,.5,.6,.7,.75,.8,.9,1]))
    if rivals:
        s=D[c]+D[rivals[0]]
        print("paired sum abs quantiles",np.quantile(abs(s),[0,.25,.5,.75,.9,1]))
        print("near-exact antisymmetric coordinates",np.flatnonzero(abs(s)<1e-10).tolist())
