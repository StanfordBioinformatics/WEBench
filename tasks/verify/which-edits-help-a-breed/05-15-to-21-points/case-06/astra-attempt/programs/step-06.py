# WHY: Measure changes on strongly class-supporting weight coordinates and inspect remaining edits.
import numpy as np
F=np.asarray(W["fc2_w"]); cs=[14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    print("\nEDIT",j,"class",c)
    for thresh in [0,.05,.08,.1]:
        ix=F[c]>thresh
        print("positive-weight threshold",thresh,"n",ix.sum(),
              "delta sum",round(d[ix].sum(),6),"weighted sum",round(d[ix]@F[c,ix],6),
              "sign count",int(np.sum(d[ix]>0)),int(np.sum(d[ix]<0)))
    ix=np.argsort(-F[c])[:16]
    print("top class coords:",[(int(k),round(F[c,k],4),round(d[k],6)) for k in ix])
    if j>=7:
        for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
            v=D[r]; ix=np.argsort(-abs(v))[:40]
            print("changed row",r,"largest coordinates (i, delta, class-weight, row-weight):")
            print([(int(k),round(v[k],6),round(F[c,k],5),round(F[r,k],5)) for k in ix])
