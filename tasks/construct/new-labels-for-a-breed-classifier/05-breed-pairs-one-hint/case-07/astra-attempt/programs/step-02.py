# WHY: Construct each target row as the smallest coordinatewise majorant of its two source rows.
import numpy as np
pairs = np.array([
    [0,3], [6,8], [2,5], [11,17], [13,16],
    [15,19], [12,14], [7,18], [9,10], [1,4]
], dtype=np.int64)
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_fc2_w = np.maximum(A[pairs[:,0]], A[pairs[:,1]])
new_fc2_b = np.maximum(b[pairs[:,0]], b[pairs[:,1]])
assert new_fc2_w.shape == (10,128)
assert new_fc2_b.shape == (10,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Shapes and dtypes:", new_fc2_w.shape, new_fc2_w.dtype, new_fc2_b.shape, new_fc2_b.dtype)
print("Maximum absolute coefficient:", max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()))
