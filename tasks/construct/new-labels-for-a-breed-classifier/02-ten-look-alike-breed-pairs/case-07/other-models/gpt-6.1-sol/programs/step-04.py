# WHY: Construct each target logit as the arithmetic mean of its two source-breed affine logits.
import numpy as np
z = np.load("/work/source_weights.npz")
pairs = np.array([
    [0, 3], [6, 8], [2, 5], [11, 17], [13, 16],
    [15, 19], [12, 14], [7, 18], [9, 10], [1, 4]
], dtype=np.int64)

new_fc2_w = np.asarray(z["fc2_w"][pairs].mean(axis=1), dtype=np.float64)
new_fc2_b = np.asarray(z["fc2_b"][pairs].mean(axis=1), dtype=np.float64)

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Saved /work/answer.npz")
print("Shapes:", new_fc2_w.shape, new_fc2_b.shape)
print("Dtypes:", new_fc2_w.dtype, new_fc2_b.dtype)
