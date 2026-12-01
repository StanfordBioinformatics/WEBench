# WHY: Construct each merged-class row as the coordinatewise maximum of its two source rows, including the bias.
import numpy as np
from pathlib import Path

pairs = np.array([
    [10, 11], [5, 6], [14, 19], [15, 17], [3, 4],
    [0, 1], [16, 18], [8, 9], [12, 13], [2, 7]
])
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_w = np.maximum(A[pairs[:, 0]], A[pairs[:, 1]])
new_b = np.maximum(b[pairs[:, 0]], b[pairs[:, 1]])

assert new_w.shape == (10, 128) and new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
for side in (0, 1):
    assert np.all(new_w >= A[pairs[:, side]])
    assert np.all(new_b >= b[pairs[:, side]])

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("Shapes/dtypes:", new_w.shape, new_w.dtype, new_b.shape, new_b.dtype)
print("Maximum absolute entry:", max(np.abs(new_w).max(), np.abs(new_b).max()))
print("Verified coefficientwise upper-envelope inequalities for every pair.")
