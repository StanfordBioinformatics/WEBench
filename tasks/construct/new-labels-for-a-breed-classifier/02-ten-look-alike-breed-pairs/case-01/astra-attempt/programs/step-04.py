# WHY: Construct the target head by averaging each specified pair of source weight rows and biases.
import numpy as np
pairs = np.array([
    [3,4], [8,9], [16,19], [6,7], [13,14],
    [1,5], [12,18], [10,11], [0,2], [15,17]
], dtype=np.int64)
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_fc2_w = A[pairs].mean(axis=1, dtype=np.float64)
new_fc2_b = b[pairs].mean(axis=1, dtype=np.float64)
assert new_fc2_w.shape == (10,128)
assert new_fc2_b.shape == (10,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Dtypes:", new_fc2_w.dtype, new_fc2_b.dtype)
print("Largest absolute entry:", max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()))
