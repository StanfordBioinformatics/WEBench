# WHY: Encode the inferred relabelling as the required one-hot matrix, without modifying any weights.
import numpy as np
labels=np.array([5,6,6,5,4,5,6,6,5,9,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
assert np.all(M.sum(axis=1)==1.0)
with np.load("/work/weights_copy.npz") as original:
    assert all(np.array_equal(W[k],original[k]) for k in W)
print("Labels by breed index:",labels.tolist())
print("Saved /work/answer.npz; supplied weights remain unchanged.")
