# WHY: Compare target and rival edit coefficients on features selected solely from classifier weights.
import numpy as np
Z=np.load("/work/weights.npz")
A=Z["fc2_w"]; B=Z["fc1_w"]
C=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(C):
    D=Z[f"edit{j}_dw"]; rows=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    top=np.argsort(A[c])[-16:][::-1]
    print("\nEDIT",j,"target",c,"changed rows",rows)
    print("k    fc2_c   "+" ".join(f"d{r:02d}" for r in rows))
    for k in top:
        print(f"{k:3} {A[c,k]:9.5f} "+" ".join(f"{D[r,k]:10.6f}" for r in rows))
    for r in rows:
        d=D[r]
        print("row",r,"positive-weight weighted dots at thresholds:",
              [(t,round(np.dot(d,np.maximum(A[c]-t,0)),6))
               for t in [0,.03,.05,.07,.09]])
        # Compare edit direction to target relative to average other output rows.
        rel=A[c]-A.mean(0)
        print("relative-weight dots:",
              [(t,round(np.dot(d,np.maximum(rel-t,0)),6))
               for t in [0,.03,.05,.07,.09]])
