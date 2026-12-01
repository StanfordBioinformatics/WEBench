# WHY: Construct the ten-class head by averaging the weights and biases of each specified breed pair.
import numpy as np

pairs = np.array([
    [16, 18], [1, 5], [14, 19], [6, 7], [2, 3],
    [8, 11], [12, 13], [0, 4], [15, 17], [9, 10]
], dtype=np.int64)

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_fc2_w = A[pairs].mean(axis=1, dtype=np.float64)
new_fc2_b = b[pairs].mean(axis=1, dtype=np.float64)

assert sorted(pairs.ravel().tolist()) == list(range(20))
assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
with np.load("/work/answer.npz") as saved:
    assert set(saved.files) == {"new_fc2_w", "new_fc2_b"}
    for key in saved.files:
        assert saved[key].dtype == np.float64
print("Wrote /work/answer.npz")
print("Shapes:", new_fc2_w.shape, new_fc2_b.shape)
print("Maximum absolute entries:", np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max())
print("No network executions or photographic accuracy tests were performed.")
