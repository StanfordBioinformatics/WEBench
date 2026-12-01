# WHY: Write the inferred score matrix directly, without fitting, and verify that all supplied weights remain unchanged.
import numpy as np
mapping=np.array([2,7,1,3,4,5,6,0],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
original=np.load("/work/weights_copy.npz")
unchanged=all(np.array_equal(np.asarray(W[k]),original[k]) for k in original.files)
assert unchanged
assert S.shape==(8,8) and S.dtype==np.float64 and np.isfinite(S).all()
print("Row maxima:",S.argmax(axis=1).tolist())
print("Every supplied array unchanged:",unchanged)
print("Saved /work/answer.npz")
