# WHY: Construct the tightest affine upper bound over h >= 0 for each pair of breed logits.
import numpy as np

pairs = np.array([
    [6, 8], [13, 15], [7, 18], [2, 4], [12, 17],
    [11, 19], [14, 16], [3, 5], [9, 10], [0, 1]
], dtype=np.int64)

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_fc2_w = np.maximum(A[pairs[:, 0]], A[pairs[:, 1]])
new_fc2_b = np.maximum(b[pairs[:, 0]], b[pairs[:, 1]])

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
assert np.all(np.isfinite(new_fc2_w)) and np.all(np.isfinite(new_fc2_b))
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6
for c, (i, j) in enumerate(pairs):
    assert np.all(new_fc2_w[c] >= A[i])
    assert np.all(new_fc2_w[c] >= A[j])
    assert new_fc2_b[c] >= b[i] and new_fc2_b[c] >= b[j]

np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w,
         new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Verified coefficientwise domination for all 10 pairs.")
print("Shapes/dtypes:", new_fc2_w.shape, new_fc2_w.dtype,
      new_fc2_b.shape, new_fc2_b.dtype)
