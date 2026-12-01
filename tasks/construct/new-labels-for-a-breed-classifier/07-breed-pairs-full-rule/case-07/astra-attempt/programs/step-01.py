# WHY: Construct the suggested smooth-maximum output layer from weights only,
# and measure its temperatures and submission validity without running a network.
import numpy as np

w = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
pairs = np.array([
    [0, 3], [6, 8], [2, 5], [11, 17], [13, 16],
    [15, 19], [12, 14], [7, 18], [9, 10], [1, 4]
], dtype=np.int64)

weight_std = float(np.std(w, ddof=0))
bias_std = float(np.std(b, ddof=0))
t = 0.3 * weight_std
s = 0.3 * bias_std
assert t > 0 and s > 0

new_fc2_w = t * (
    np.logaddexp(w[pairs[:, 0]] / t, w[pairs[:, 1]] / t)
    - np.log(2.0)
)
new_fc2_b = s * (
    np.logaddexp(b[pairs[:, 0]] / s, b[pairs[:, 1]] / s)
    - np.log(2.0)
)

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
for array in (new_fc2_w, new_fc2_b):
    assert array.dtype == np.float64
    assert np.isfinite(array).all()
    assert np.max(np.abs(array)) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_fc2_w,
         new_fc2_b=new_fc2_b)

print("Construction measurements:")
print(f"fc2_w population std={weight_std:.12g}; temperature t={t:.12g}")
print(f"fc2_b population std={bias_std:.12g}; temperature s={s:.12g}")
print("new_fc2_w:", new_fc2_w.shape, new_fc2_w.dtype,
      "range:", (float(new_fc2_w.min()), float(new_fc2_w.max())))
print("new_fc2_b:", new_fc2_b.shape, new_fc2_b.dtype,
      "range:", (float(new_fc2_b.min()), float(new_fc2_b.max())))
print("Saved /work/answer.npz; all entries finite and within limits.")
