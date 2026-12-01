# WHY: Calculate algebraic alignments with weight-derived class directions; no input or hidden activation is evaluated.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=160)
F=W["fc2_w"]
A=W["fc1_w"]
C=[3,8,14,10,12,6,11,5,9,2]
Fc=F-F.mean(axis=0)
print("Columns: j,row, norm, sum, dot_Fc, dot_positive_Fc, dot_positive_F, dot_row_sum, dot_bias")
for j,c in enumerate(C):
    D=W[f"edit{j}_dw"]
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]
        print(j,r, *np.round([np.linalg.norm(v),v.sum(),v@Fc[c],v@np.maximum(Fc[c],0),
                              v@np.maximum(F[c],0),v@A.sum(axis=1),v@W["fc1_b"]],6))
    v=D[c]
    small=v[np.abs(v)<0.005]
    print("tail",len(small),"range",np.round([small.min(),small.max()],8),"mean",small.mean(),
          "first",small[:16])
    # A weight-only family of soft class directions, not image-derived features.
    print("positive class contrast powers",[round(v@(np.maximum(Fc[c],0)**p),6) for p in [0.5,1,2,3]])
    print("all class positive alignments",np.round(np.maximum(Fc,0)@v,5))
    others=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    for r in others[others!=c]:
        print("target minus rival",r,"positive alignments",
              np.round(np.maximum(Fc,0)@(D[c]-D[r]),5))
