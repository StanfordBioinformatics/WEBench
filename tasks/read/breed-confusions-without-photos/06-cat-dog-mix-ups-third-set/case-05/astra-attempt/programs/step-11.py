# WHY: Save the inferred confusion map in the required format and verify that supplied weights remain unchanged.
import numpy as np
f=np.array([1,0,3,2,6,7,4,5])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
original=np.load("/work/weights_copy.npz")
print("weights unchanged:",all(np.array_equal(np.asarray(W[k]),original[k]) for k in W))
print("row argmax:",S.argmax(axis=1))
print("schema:",S.shape,S.dtype,"finite:",np.isfinite(S).all())
