# WHY: Write the analytically defined paired-breed upper-envelope layer; no behavioral fitting.
import numpy as np

pairs = np.array([
    [8, 9], [4, 5], [3, 7], [0, 1], [11, 12],
    [15, 16], [2, 6], [10, 13], [14, 19], [17, 18]
], dtype=np.int64)

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_fc2_w = np.maximum(A[pairs[:, 0]], A[pairs[:, 1]])
new_fc2_b = np.maximum(b[pairs[:, 0]], b[pairs[:, 1]])

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
assert new_fc2_w.dtype == new_fc2_b.dtype == np.dtype("float64")
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.abs(new_fc2_w).max() <= 1e6
assert np.abs(new_fc2_b).max() <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w,
         new_fc2_b=new_fc2_b)
print("Wrote /work/answer.npz")
print("Maximum absolute weight:", np.abs(new_fc2_w).max())
print("Maximum absolute bias:", np.abs(new_fc2_b).max())
