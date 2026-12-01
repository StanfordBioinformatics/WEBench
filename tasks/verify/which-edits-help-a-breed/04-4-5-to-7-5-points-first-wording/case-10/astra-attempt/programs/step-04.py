# WHY: Identify sparse edit structure and weight-only indicators of relevant versus weak head coordinates.
import numpy as np
F=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    active=np.flatnonzero(np.max(abs(D),axis=0)>0.0037)
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"breed",c,"rows",rows.tolist(),"support",len(active))
    print(" col | edit(s) | breed weight | centered breed weight | fc1 row sum")
    for k in active:
        print(k, np.round(D[rows,k],4).tolist(),round(F[c,k],4),
              round(F[c,k]-F[:,k].mean(),4),round(B[k].sum(),3))
    d=D[c]; ps=np.maximum(F[c]-F.mean(0),0)
    print("scores: sum,bias,fc1sum,fc1norm,fc2norm,posbreed,fc1gram",
          np.round([d.sum(),d@b,d@B.sum(1),d@np.linalg.norm(B,axis=1),
            d@np.linalg.norm(F,axis=0),d@ps,
            d@(B@B.T)@(F[c]-F.mean(0))],5))
