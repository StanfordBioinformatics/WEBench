# WHY: Construct the hinted merged-class head directly from source weights.
import numpy as np

w = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
assert w.shape == (20, 128) and b.shape == (20,)

pairs = np.array([
    [4, 5], [13, 17], [10, 11], [15, 18], [0, 3],
    [6, 7], [8, 9], [12, 19], [14, 16], [1, 2]
], dtype=np.int64)

w_std = float(np.std(w, ddof=0))
b_std = float(np.std(b, ddof=0))
t = 0.3 * w_std
s = 0.3 * b_std

def smooth_max(a, b, temperature):
    if temperature == 0.0:
        return np.maximum(a, b)
    return temperature * (
        np.logaddexp(a / temperature, b / temperature) - np.log(2.0)
    )

new_w = np.asarray(
    smooth_max(w[pairs[:, 0]], w[pairs[:, 1]], t), dtype=np.float64
)
new_b = np.asarray(
    smooth_max(b[pairs[:, 0]], b[pairs[:, 1]], s), dtype=np.float64
)

assert new_w.shape == (10, 128) and new_b.shape == (10,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6
assert np.max(np.abs(new_b)) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
print("Construction block measurements:")
print(f"fc2_w population std={w_std:.12g}; temperature={t:.12g}")
print(f"fc2_b population std={b_std:.12g}; temperature={s:.12g}")
print("new_fc2_w range:", float(new_w.min()), float(new_w.max()))
print("new_fc2_b range:", float(new_b.min()), float(new_b.max()))
print("Saved /work/answer.npz")
