# WHY: Measure each edit's sign on its target's strongest positive output weights, excluding tiny coefficients.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[3,9,19,8,13,14,17,12,15,1]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    print("\nEDIT",j,"TARGET",c)
    inds=np.argsort(F[c])[::-1][:20]
    print("Top 20 target weights: (unit, weight, edit)")
    print([(int(k),round(F[c,k],5),round(d[k],6)) for k in inds])
    for threshold in [0, .04, .06, .08]:
        sel=(F[c]>threshold)&(abs(d)>.01)
        print("threshold",threshold,"n",int(sum(sel)),"positive",int(sum(d[sel]>0)),
              "negative",int(sum(d[sel]<0)),
              "dot",round(d[sel]@F[c,sel],6),"sum",round(d[sel].sum(),6))
    nz=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    for r in nz[nz!=c]:
        sel=(F[c]>.06)&(abs(d)>.01)
        print("other changed row",r,"on these coordinates:",
              np.round(D[r,sel],5),"target:",np.round(d[sel],5))
