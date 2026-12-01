# WHY: Measure edit alignment with directions derived solely from the original output weights.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[1,12,19,16,3,6,7,14,5,13]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    changed=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    rivals=[r for r in changed if r!=c]
    v=D[c] if not rivals else D[c]-D[rivals[0]]
    order=np.argsort(F[c])[::-1]
    print("\nedit",j,"target",c,"changed rival",rivals)
    print("top 16: (unit, source weight, margin edit)")
    print([(int(k),round(float(F[c,k]),4),round(float(v[k]),4)) for k in order[:16]])
    print("top-k weighted scores:",[(k,round(float(v[order[:k]]@F[c,order[:k]]),6)) for k in [4,6,8,10,12,16,20,24]])
    print("threshold scores:",[(t,round(float(v@np.maximum(F[c]-t,0)),6)) for t in [.06,.07,.08,.09,.10]])
    print("top-16 excluding fc1 row sum < -1.8:",
          sum(float(v[k]*F[c,k]) for k in order[:16] if A[k].sum()>=-1.8))
