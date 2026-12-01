# WHY: Construct a weight-only affine envelope for each paired-breed log-sum-exp score.
import numpy as np

pairs = np.array([
    [3, 4], [8, 9], [16, 19], [6, 7], [13, 14],
    [1, 5], [12, 18], [10, 11], [0, 2], [15, 17]
], dtype=np.int64)

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)

new_fc2_w = np.maximum(A[pairs[:, 0]], A[pairs[:, 1]])
new_fc2_b = np.logaddexp(b[pairs[:, 0]], b[pairs[:, 1]])

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
assert new_fc2_w.dtype == new_fc2_b.dtype == np.dtype("float64")
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w,
         new_fc2_b=new_fc2_b)

print("Saved /work/answer.npz")
print("new_fc2_w:", new_fc2_w.shape, new_fc2_w.dtype,
      "range", (new_fc2_w.min(), new_fc2_w.max()))
print("new_fc2_b:", new_fc2_b.shape, new_fc2_b.dtype,
      "range", (new_fc2_b.min(), new_fc2_b.max()))
print("All entries finite and within bounds.")
