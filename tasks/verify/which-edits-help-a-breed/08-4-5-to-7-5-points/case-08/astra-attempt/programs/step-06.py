# WHY: Inspect edits on the highest-ranked target classifier weights, independent of any network behavior.
import numpy as np
A=np.asarray(W["fc2_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    idx=np.argsort(A[c])[::-1][:20]
    print("edit",j,"target",c)
    print("units",idx)
    print("target weights",np.round(A[c,idx],4))
    print("target changes",np.round(D[c,idx],5))
    rr=[int(r) for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12) if r!=c]
    if rr:
        print("rival changes",np.round(D[rr[0],idx],5))
