# WHY: Test the stability of weight-only alignment signs under several fixed weighting rules, then save the inferred verdict vector.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
ans=np.array([1,1,0,1,1,1,1,0,1,0],dtype=np.float64)
print("j: target alignment / target-minus-changed-competitor alignment")
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rivals=[r for r in range(20) if r!=c and np.any(D[r])]
    d=D[c]
    rel=d-D[rivals[0]] if rivals else d
    results=[]
    for power in [1,2,3,4]:
        v=np.maximum(F[c],0)**power
        v/=np.linalg.norm(v)
        results.append((float(d@v),float(rel@v)))
    print(j, "powers 1..4:", np.round(results,6).tolist())
    results=[]
    for threshold in [.04,.06,.08,.09]:
        v=np.maximum(F[c]-threshold,0)
        if np.linalg.norm(v)>0:
            v/=np.linalg.norm(v)
        results.append((float(d@v),float(rel@v)))
    print("  thresholds .04,.06,.08,.09:",np.round(results,6).tolist())
np.savez("/work/answer.npz",raises=ans)
print("Saved raises:",ans.tolist())
