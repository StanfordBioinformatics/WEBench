# WHY: Compare all changed output rows on features strongly associated with each named breed, using weights only.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    changed=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    strong=np.flatnonzero(F[c]>.085)
    print("\nEDIT",j,"target",c,"changed",changed.tolist())
    print("strong coordinate: fc2[target], fc1_sum, edit coefficients for changed rows")
    for k in strong[np.argsort(-F[c,strong])]:
        print(k,round(F[c,k],4),round(A[k].sum(),3),np.round(D[changed,k],5))
    for threshold in [0,.04,.06,.08,.09,.1]:
        v=np.maximum(F[c]-threshold,0)
        print("threshold",threshold,"row products",np.round(D[changed]@v,6),
              "target-minus-other",np.round((D[c]-D[changed])@v,6))
