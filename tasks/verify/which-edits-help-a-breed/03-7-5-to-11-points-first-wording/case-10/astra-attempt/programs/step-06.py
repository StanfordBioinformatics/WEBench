# WHY: Test robustness of a weight-only sign inference on each breed's strongest positive output weights.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    order=np.argsort(F[c])[::-1]
    changed=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    other=[r for r in changed if r!=c]
    print("\nEDIT",j,"breed",c)
    print("top 16: unit, original weight, target delta"+
          (", competitor delta" if other else ""))
    for k in order[:16]:
        vals=[int(k),round(float(F[c,k]),6),round(float(D[c,k]),6)]
        if other: vals.append(round(float(D[other[0],k]),6))
        print(vals)
    for n in [3,5,7,9,11,15,20,32]:
        k=order[:n]
        v=np.maximum(F[c,k],0)
        target_score=D[c,k]@v
        margin_score=(D[c,k]-(D[other[0],k] if other else 0))@v
        print("top",n,"target alignment",round(float(target_score),6),
              "pairwise alignment",round(float(margin_score),6))
