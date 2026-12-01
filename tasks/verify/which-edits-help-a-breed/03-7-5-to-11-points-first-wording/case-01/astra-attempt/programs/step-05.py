# WHY: Measure edit alignment on weight-defined feature subsets; no activations or examples are computed.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    print("\nedit",j,"breed",c)
    for lo,hi in [(-np.inf,-.08),(-.08,0),(0,.08),(.08,np.inf)]:
        mask=(F[c]>=lo)&(F[c]<hi)
        print("F interval",lo,hi,"n",mask.sum(),"edit sum",round(d[mask].sum(),6),
              "edit dot F",round(d[mask]@F[c,mask],6),
              "edit norm",round(np.linalg.norm(d[mask]),6),
              "large + / -",int(np.sum(d[mask]>.005)),int(np.sum(d[mask]<-.005)))
    mask=F[c]>.08
    print("support units",np.flatnonzero(mask))
    print("support coefficients",np.round(d[mask],6))
    print("support F weights",np.round(F[c,mask],6))
    other=[r for r in range(20) if r!=c and np.any(D[r])]
    if other:
        m=d-D[other[0]]
        print("relative support sum",m[mask].sum(),"relative support dot F",m[mask]@F[c,mask])
print("\nSum-of-row statistics per class")
print(np.round(F.sum(axis=1),4))
