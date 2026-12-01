# WHY: Construct the ten target rows by equal-weight averaging of the specified source breed rows and biases.
import numpy as np

pairs = np.array([
    [15, 19], [1, 4], [14, 18], [10, 13], [2, 7],
    [16, 17], [5, 6], [3, 8], [0, 9], [11, 12]
], dtype=np.int64)

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
new_fc2_w = np.mean(A[pairs], axis=1, dtype=np.float64)
new_fc2_b = np.mean(b[pairs], axis=1, dtype=np.float64)

assert sorted(pairs.ravel().tolist()) == list(range(20))
assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert max(np.abs(new_fc2_w).max(), np.abs(new_fc2_b).max()) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w,
         new_fc2_b=new_fc2_b)

with np.load("/work/answer.npz") as saved:
    assert set(saved.files) == {"new_fc2_w", "new_fc2_b"}
    for name in saved.files:
        print(name, saved[name].shape, saved[name].dtype,
              "max_abs", np.abs(saved[name]).max())
print("Saved /work/answer.npz; no fixed network arrays were changed.")
