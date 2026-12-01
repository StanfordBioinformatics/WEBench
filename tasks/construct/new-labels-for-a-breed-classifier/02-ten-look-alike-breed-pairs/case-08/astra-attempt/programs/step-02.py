# WHY: Construct the prescribed pair-mean output layer directly from source weights, without fitting or running a network.
import numpy as np

pairs = np.array([
    [4, 5], [13, 17], [10, 11], [15, 18], [0, 3],
    [6, 7], [8, 9], [12, 19], [14, 16], [1, 2]
], dtype=np.int64)

new_w = np.asarray(W["fc2_w"], dtype=np.float64)[pairs].mean(axis=1)
new_b = np.asarray(W["fc2_b"], dtype=np.float64)[pairs].mean(axis=1)

assert new_w.shape == (10, 128) and new_b.shape == (10,)
assert new_w.dtype == new_b.dtype == np.dtype("float64")
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Saved /work/answer.npz")
print("Shapes:", new_w.shape, new_b.shape)
print("Maximum absolute entries:", np.abs(new_w).max(), np.abs(new_b).max())
