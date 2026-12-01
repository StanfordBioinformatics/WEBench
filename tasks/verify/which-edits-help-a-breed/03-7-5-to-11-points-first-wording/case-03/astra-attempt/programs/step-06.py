# WHY: Verify the identified weight-level signal and save the inferred verdict vector; no network is evaluated.
import numpy as np
F=np.asarray(W["fc2_w"])
breeds=[17,13,2,7,18,4,0,12,14,8]
core_sizes=[11,10,7,11,12,11,7,6,5,11]
raises=np.array([0,0,0,1,0,1,0,0,0,1],dtype=np.float64)
for j,(c,k) in enumerate(zip(breeds,core_sizes)):
    D=np.asarray(W[f"edit{j}_dw"])
    ix=np.argsort(F[c])[::-1][:k]
    sign=1 if raises[j] else -1
    assert np.all(sign*D[c,ix]>0)
    rivals=[r for r in np.flatnonzero(np.linalg.norm(D,axis=1)) if r!=c]
    residual=float(np.max(np.abs(D[c,ix]+D[rivals[0],ix]))) if rivals else None
    print(j,"core size",k,"direction",sign,"paired cancellation error",residual)
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
