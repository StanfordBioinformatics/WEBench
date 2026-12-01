# WHY: Encode the inferred breed-to-output map; no fitting or weight changes.
import numpy as np
f=np.array([3,7,5,0,6,2,4,1],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
a=np.load("/work/answer.npz")
assert a.files==["S"]
assert a["S"].shape==(8,8)
assert a["S"].dtype==np.float64
assert np.isfinite(a["S"]).all()
print("Row argmax:",a["S"].argmax(axis=1).tolist())
print("Saved /work/answer.npz")
