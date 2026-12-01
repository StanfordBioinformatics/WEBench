# WHY: Construct a linear midpoint between pair-average logits and their nonnegative-feature upper envelope, using only supplied weights.
import numpy as np

pairs = np.array([
    [6, 8], [13, 15], [7, 18], [2, 4], [12, 17],
    [11, 19], [14, 16], [3, 5], [9, 10], [0, 1]
], dtype=np.int64)

A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
left_w, right_w = A[pairs[:, 0]], A[pairs[:, 1]]
left_b, right_b = b[pairs[:, 0]], b[pairs[:, 1]]

mean_w = 0.5 * (left_w + right_w)
mean_b = 0.5 * (left_b + right_b)
upper_w = np.maximum(left_w, right_w)
upper_b = np.maximum(left_b, right_b)

new_fc2_w = np.ascontiguousarray(0.5 * (mean_w + upper_w), dtype=np.float64)
new_fc2_b = np.ascontiguousarray(0.5 * (mean_b + upper_b), dtype=np.float64)

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
assert np.all(np.isfinite(new_fc2_w)) and np.all(np.isfinite(new_fc2_b))
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
with np.load("/work/answer.npz") as z:
    assert set(z.files) == {"new_fc2_w", "new_fc2_b"}
    for name in z.files:
        print(name, z[name].shape, z[name].dtype,
              "max absolute entry", float(np.abs(z[name]).max()))
print("Saved /work/answer.npz; no network evaluations or fitting were used.")
