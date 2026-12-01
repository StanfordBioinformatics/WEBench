# WHY: Construct the analytic nonnegative-feature union head and verify its coefficientwise bounds.
import numpy as np
D = np.load("/work/supplied_head.npz")
A = D["fc2_w"]
b = D["fc2_b"]
pairs = D["pairs"]

new_w = np.maximum(A[pairs[:, 0]], A[pairs[:, 1]]).astype(np.float64)
new_b = np.maximum(b[pairs[:, 0]], b[pairs[:, 1]]).astype(np.float64)

assert new_w.shape == (10, 128)
assert new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6
assert np.max(np.abs(new_b)) <= 1e6
for side in range(2):
    assert np.all(new_w >= A[pairs[:, side]])
    assert np.all(new_b >= b[pairs[:, side]])

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("All 20 coefficientwise upper-bound certificates verified.")
print("Shapes and dtypes:", new_w.shape, new_w.dtype, new_b.shape, new_b.dtype)
