# WHY: Compare edit signs on strongly positive target-class weight features; this uses only the supplied weight matrices.
import numpy as np
F=np.asarray(W["fc2_w"])
classes=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    ids=np.argsort(-F[c])
    print("\nEDIT",j,"class",c)
    print("top 32 target-weight features: (rank, feature, source weight, target edit)")
    print([(r+1,int(k),round(float(F[c,k]),5),round(float(d[k]),6)) for r,k in enumerate(ids[:32])])
    for n in [8,12,16,20,24,32,48,64]:
        mask=ids[:n]
        print("top",n,"target edit sum",round(d[mask].sum(),6),"signs",int(np.sum(d[mask]>0)),int(np.sum(d[mask]<0)),
              "weighted sum",round(d[mask]@F[c,mask],6))
    rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    if len(rows)==2:
        r=next(int(x) for x in rows if x!=c)
        same=(D[c]==-D[r])
        ranks=np.empty(128,dtype=int); ranks[ids]=np.arange(1,129)
        print("ranks of exact antisymmetric coefficients:",ranks[same])
