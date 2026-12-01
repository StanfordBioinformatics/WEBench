# WHY: Check consistency of the weight-derived directional clue across all target-supporting coordinates.
import numpy as np
A=np.asarray(W["fc2_w"])
targets=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    mask=A[c]>.08
    print("EDIT",j,"count",sum(mask),"signs",np.sign(d[mask]).astype(int).tolist(),
          "sum",round(d[mask].sum(),8),"min/max",np.round([d[mask].min(),d[mask].max()],8))
    print("coordinates",[(int(k),round(A[c,k],6),round(d[k],8)) for k in np.flatnonzero(mask)])
    for threshold in [.06,.07,.08,.09,.10,.11]:
        keep=A[c]>threshold
        print("threshold",threshold,"sum",round(d[keep].sum(),8),"weighted",round(d[keep]@A[c,keep],8),
              "+/-",int(sum(d[keep]>0)),int(sum(d[keep]<0)))
