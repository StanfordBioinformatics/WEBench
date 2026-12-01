# WHY: Record the weight-based verdicts and verify the salient-support sign pattern; no network is run.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
raises=np.array([1,1,0,1,1,1,1,0,1,0],dtype=np.float64)
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    mask=(F[c]>.08)&(np.abs(D[c])>.005)
    vals=D[c,mask]
    print("edit",j,"salient coordinates",np.flatnonzero(mask).tolist(),
          "positive",int(np.sum(vals>0)),"negative",int(np.sum(vals<0)))
    assert len(vals)>0
    assert np.all(vals>0) if raises[j] else np.all(vals<0)
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
