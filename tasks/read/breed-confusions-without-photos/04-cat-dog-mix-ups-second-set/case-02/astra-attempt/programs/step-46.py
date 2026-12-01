# WHY: Write the selected, previously recorded map alternative as the required score matrix.
import numpy as np
maps=np.load("/work/fixed_map_alternatives.npy")
f=maps[6]
assert np.array_equal(f,[2,5,0,4,3,1,6,7])
S=np.eye(8,dtype=np.float64)[f]
np.savez("/work/answer.npz",S=S)
saved=np.load("/work/weights_copy.npz")
unchanged=all(np.array_equal(np.asarray(W[k]),saved[k]) for k in W)
assert unchanged
print("Row argmaxes:",S.argmax(1).tolist())
print("Shape/dtype:",S.shape,S.dtype)
print("Supplied weights unchanged:",unchanged)
