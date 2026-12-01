# WHY: Check whether the inferred signs are supported by coherent changes on positively weighted target features.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[1,12,19,16,3,6,7,14,5,13]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nedit",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]
        ix=np.flatnonzero((F[c]>0)&(abs(d)>.005))
        ix=ix[np.argsort(-abs(d[ix]*F[c,ix]))]
        print("row",r,"changed positive-target coordinates (index,delta,target weight):")
        print([(int(k),round(d[k],6),round(F[c,k],6)) for k in ix])
        print("positive-target alignment by coefficient cutoff:",
              [(t,round(float((d*(abs(d)>t))@np.maximum(F[c],0)),6))
               for t in [0,.004,.01,.02,.05,.1]])
        for t in [0,.03,.06,.1]:
            ix=F[c]>t
            print("target-weight threshold",t,
                  "delta sum",round(d[ix].sum(),6),
                  "positive delta mass",round(np.maximum(d[ix],0).sum(),6),
                  "negative delta mass",round(np.minimum(d[ix],0).sum(),6))
