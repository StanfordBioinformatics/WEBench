# WHY: Identify exact algebraic pairing and sparse-component structure in the supplied edit weights.
import numpy as np
classes=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    print("\nEDIT",j,"target",c)
    for r in rows:
        d=D[r]
        ix=np.flatnonzero(np.abs(d)>.0039)
        print("row",r,"non-tiny count",len(ix))
        print(list(zip(ix.tolist(),np.round(d[ix],7).tolist())))
    if len(rows)==2:
        r=next(r for r in rows if r!=c)
        pair=(np.abs(D[c]+D[r])<1e-12)&(np.abs(D[c])>1e-5)
        ix=np.flatnonzero(pair)
        print("exact antisymmetric target coefficients:",list(zip(ix.tolist(),np.round(D[c,ix],8).tolist())))
        print("paired sum:",D[c,ix].sum(),"L1:",np.abs(D[c,ix]).sum())
