# WHY: Construct the suggested smooth-maximum head from weights only,
# and measure its temperatures, shapes, dtypes, and entry bounds.
import numpy as np

w = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
assert w.shape == (20, 128) and b.shape == (20,)

pairs = np.array([
    [6, 8], [13, 15], [7, 18], [2, 4], [12, 17],
    [11, 19], [14, 16], [3, 5], [9, 10], [0, 1]
], dtype=np.int64)

w_std = float(np.std(w, ddof=0))
b_std = float(np.std(b, ddof=0))
t = 0.3 * w_std
s = 0.3 * b_std

def smooth_maximum(a, b, temperature):
    if temperature == 0.0:
        return np.maximum(a, b)
    return temperature * (
        np.logaddexp(a / temperature, b / temperature) - np.log(2.0)
    )

new_w = smooth_maximum(w[pairs[:, 0]], w[pairs[:, 1]], t)
new_b = smooth_maximum(b[pairs[:, 0]], b[pairs[:, 1]], s)
new_w = np.asarray(new_w, dtype=np.float64)
new_b = np.asarray(new_b, dtype=np.float64)

assert new_w.shape == (10, 128) and new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6
assert np.max(np.abs(new_b)) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)

print("Weight-only smooth-maximum construction")
print(f"source weight std={w_std:.12g}; t={t:.12g}")
print(f"source bias std={b_std:.12g}; s={s:.12g}")
for name, array in [("new_fc2_w", new_w), ("new_fc2_b", new_b)]:
    print(name, "shape=", array.shape, "dtype=", array.dtype,
          "min=", float(array.min()), "max=", float(array.max()),
          "finite=", bool(np.isfinite(array).all()))
