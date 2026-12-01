# WHY: Compare target and competitor edits on class-supporting weight coordinates.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    if len(rows)==1:
        continue
    r=int(next(r for r in rows if r!=c))
    print("\nEDIT",j,"target",c,"competitor",r)
    for label,idx in [
        ("target largest weights",np.argsort(F[c])[::-1][:15]),
        ("competitor largest weights",np.argsort(F[r])[::-1][:15])]:
        print(label,": idx F_target F_comp D_target D_comp D_margin")
        print(np.round(np.column_stack([idx,F[c,idx],F[r,idx],D[c,idx],D[r,idx],D[c,idx]-D[r,idx]]),6))
    for k in [5,8,10,12,16,24,40,64]:
        idx=np.argsort(F[c])[::-1][:k]
        print("k",k,"target shift alignment",round(D[c,idx]@F[c,idx],6),
              "competitor shift alignment",round(D[r,idx]@F[c,idx],6),
              "margin alignment",round((D[c,idx]-D[r,idx])@F[c,idx],6))
