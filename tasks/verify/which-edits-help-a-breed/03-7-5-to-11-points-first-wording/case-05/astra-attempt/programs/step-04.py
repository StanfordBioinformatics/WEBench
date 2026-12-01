# WHY: Decompose sparse and dense edit components and compare them with supplied weights only.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); rr=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j)
    for r in rr:
        d=D[r]; small=abs(d)<0.01; large=~small
        print("row",r,"small n",sum(small),"small sign positive",np.mean(d[small]>0),
              "small mean",np.mean(d[small]),"large sum",d[large].sum())
        print("small head alignment",d[small]@A[c,small],
              "large head alignment",d[large]@A[c,large])
        print("large coordinates",np.flatnonzero(large).tolist())
        print("first 32 entries",np.round(d[:32],7))
        inds=np.flatnonzero(small)
        print("small corr with target head, head mean, F sum, F bias",
              [np.corrcoef(d[inds],v[inds])[0,1] for v in [A[c],A.mean(axis=0),F.sum(axis=1),W["fc1_b"]]])
    if len(rr)==2:
        u,v=D[rr]; s=(abs(u)<.01)&(abs(v)<.01)
        print("small rows same/opposite/maxdiff",np.sum(u[s]==v[s]),np.sum(u[s]==-v[s]),
              np.max(abs(u[s]-v[s])),np.max(abs(u[s]+v[s])))
        print("small-row correlation",np.corrcoef(u[s],v[s])[0,1])
