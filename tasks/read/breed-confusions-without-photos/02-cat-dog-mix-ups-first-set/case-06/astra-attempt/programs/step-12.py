# WHY: Encode the weight-derived breed-to-unit map and verify that the supplied weights remain unchanged.
import numpy as np
original=np.load("/work/weights_copy.npz")
assert set(original.files)==set(W)
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
mapping=np.array([0,2,1,3,4,5,6,7])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("All supplied weights unchanged.")
