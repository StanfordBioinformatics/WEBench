# WHY: Summarize the leading-feature edit structure and save the inferred verdicts; no network behavior is evaluated.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[14,15,19,10,4,6,3,12,1,17]
raises=np.array([1,1,1,1,0,1,0,0,1,0],dtype=np.float64)
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    order=np.argsort(-F[c])
    prefix=[]
    for k in order:
        if F[c,k]<=0 or abs(D[c,k])<=0.005:
            break
        prefix.append(int(k))
    vals=D[c,prefix]
    other=[int(r) for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0) if r!=c]
    print("edit",j,"leading feature count",len(prefix),
          "target coefficient range",(float(vals.min()),float(vals.max())),
          "consistent sign",bool(np.all(vals>0) or np.all(vals<0)))
    for r in other:
        print(" other row",r,"max antisymmetry residual",
              float(np.max(abs(D[c,prefix]+D[r,prefix]))))
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
