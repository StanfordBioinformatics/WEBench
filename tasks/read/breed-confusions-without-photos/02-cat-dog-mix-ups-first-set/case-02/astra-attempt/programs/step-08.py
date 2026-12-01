# WHY: Encode the inferred breed-to-output map as the required float64 score matrix.
import numpy as np
mapping=np.array([0,1,3,2,6,5,4,7])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
original=np.load("/work/weights_copy.npz")
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in original.files)
print("Row maxima:",S.argmax(axis=1).tolist())
print("Saved /work/answer.npz; source weights unchanged.")
