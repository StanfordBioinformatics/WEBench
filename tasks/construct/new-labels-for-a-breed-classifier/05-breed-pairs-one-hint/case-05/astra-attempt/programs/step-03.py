# WHY: Construct the minimal coefficientwise upper-envelope head for each specified breed pair.
import numpy as np
pairs = np.array([
    [13,17], [1,5], [8,9], [10,11], [0,4],
    [12,19], [6,7], [2,3], [15,18], [14,16]
], dtype=np.int64)
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_fc2_w = np.maximum(A[pairs[:,0]], A[pairs[:,1]])
new_fc2_b = np.maximum(b[pairs[:,0]], b[pairs[:,1]])
assert new_fc2_w.shape == (10,128) and new_fc2_b.shape == (10,)
assert new_fc2_w.dtype == np.float64 and new_fc2_b.dtype == np.float64
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6
for k,(i,j) in enumerate(pairs):
    assert np.all(new_fc2_w[k] >= A[i]) and np.all(new_fc2_w[k] >= A[j])
    assert new_fc2_b[k] >= b[i] and new_fc2_b[k] >= b[j]
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Wrote /work/answer.npz")
print("Maximum absolute weight:", float(np.max(np.abs(new_fc2_w))))
print("Biases:", new_fc2_b)
print("Verified coefficientwise domination of both source rows in every pair.")
