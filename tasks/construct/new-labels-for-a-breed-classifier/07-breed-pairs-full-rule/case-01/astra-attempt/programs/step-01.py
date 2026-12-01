# WHY: Construct the specified smooth-max output layer using only supplied weights.
import numpy as np

w = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
pairs = np.array([
    [3, 4], [8, 9], [16, 19], [6, 7], [13, 14],
    [1, 5], [12, 18], [10, 11], [0, 2], [15, 17]
], dtype=np.int64)

t = 0.3 * np.std(w, ddof=0)
s = 0.3 * np.std(b, ddof=0)

def smooth_max(a, b, temperature):
    if temperature == 0:
        return np.maximum(a, b)
    return (
        np.maximum(a, b)
        + temperature * np.log1p(np.exp(-np.abs(a - b) / temperature))
        - temperature * np.log(2.0)
    )

new_w = smooth_max(w[pairs[:, 0]], w[pairs[:, 1]], t)
new_b = smooth_max(b[pairs[:, 0]], b[pairs[:, 1]], s)

assert new_w.shape == (10, 128) and new_b.shape == (10,)
assert new_w.dtype == np.float64 and new_b.dtype == np.float64
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Weight standard deviation:", float(np.std(w, ddof=0)))
print("Bias standard deviation:", float(np.std(b, ddof=0)))
print("Temperatures t, s:", float(t), float(s))
print("New weight range:", float(new_w.min()), float(new_w.max()))
print("New bias range:", float(new_b.min()), float(new_b.max()))
print("Saved /work/answer.npz")
