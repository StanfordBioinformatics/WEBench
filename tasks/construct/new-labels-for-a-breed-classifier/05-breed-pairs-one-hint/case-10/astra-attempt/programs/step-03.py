# WHY: Construct each target row as the least coordinatewise upper envelope of its two source rows, valid because h >= 0.
import numpy as np
from pathlib import Path

pairs = np.array([
    [14, 16], [1, 5], [13, 18], [9, 19], [8, 12],
    [15, 17], [0, 3], [10, 11], [2, 7], [4, 6]
], dtype=np.int64)

source_w = np.asarray(W["fc2_w"], dtype=np.float64)
source_b = np.asarray(W["fc2_b"], dtype=np.float64)
new_w = np.maximum(source_w[pairs[:, 0]], source_w[pairs[:, 1]])
new_b = np.maximum(source_b[pairs[:, 0]], source_b[pairs[:, 1]])

assert new_w.shape == (10, 128) and new_b.shape == (10,)
assert new_w.dtype == np.float64 and new_b.dtype == np.float64
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6
for side in (0, 1):
    assert np.all(new_w >= source_w[pairs[:, side]])
    assert np.all(new_b >= source_b[pairs[:, side]])

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("Shapes:", new_w.shape, new_b.shape)
print("Dtypes:", new_w.dtype, new_b.dtype)
print("Maximum absolute entry:", max(np.abs(new_w).max(), np.abs(new_b).max()))
print("Coefficientwise upper-envelope inequalities verified for all ten pairs.")
