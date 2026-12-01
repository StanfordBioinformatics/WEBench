# WHY: Construct the suggested merged-class head using only supplied weights.
import numpy as np
import os

w = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
assert w.shape == (20, 128) and b.shape == (20,)

pairs = np.array([
    [13, 17], [1, 5], [8, 9], [10, 11], [0, 4],
    [12, 19], [6, 7], [2, 3], [15, 18], [14, 16]
], dtype=np.int64)

weight_sd = np.std(w, ddof=0)
bias_sd = np.std(b, ddof=0)
t = 0.3 * weight_sd
s = 0.3 * bias_sd
assert t > 0 and s > 0

a, c = pairs[:, 0], pairs[:, 1]
new_fc2_w = t * (
    np.logaddexp(w[a] / t, w[c] / t) - np.log(2.0)
)
new_fc2_b = s * (
    np.logaddexp(b[a] / s, b[c] / s) - np.log(2.0)
)

assert new_fc2_w.dtype == np.float64
assert new_fc2_b.dtype == np.float64
assert np.isfinite(new_fc2_w).all() and np.isfinite(new_fc2_b).all()
assert np.max(np.abs(new_fc2_w)) <= 1e6
assert np.max(np.abs(new_fc2_b)) <= 1e6

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)

print("Construction-block measurements:")
print("fc2 weight population SD:", float(weight_sd))
print("fc2 bias population SD:", float(bias_sd))
print("weight temperature:", float(t))
print("bias temperature:", float(s))
print("new_fc2_w:", new_fc2_w.shape, new_fc2_w.dtype,
      "range", (float(new_fc2_w.min()), float(new_fc2_w.max())))
print("new_fc2_b:", new_fc2_b.shape, new_fc2_b.dtype,
      "range", (float(new_fc2_b.min()), float(new_fc2_b.max())))
print("Saved /work/answer.npz")
