# WHY: Construct the proposed merged-class layer from weight statistics only; no network is run.
import numpy as np

pairs = np.array([
    [14, 16], [1, 5], [13, 18], [9, 19], [8, 12],
    [15, 17], [0, 3], [10, 11], [2, 7], [4, 6]
], dtype=np.int64)

source_w = np.asarray(W["fc2_w"], dtype=np.float64)
source_b = np.asarray(W["fc2_b"], dtype=np.float64)

sigma_w = float(np.std(source_w, ddof=0, dtype=np.float64))
sigma_b = float(np.std(source_b, ddof=0, dtype=np.float64))
t = 0.3 * sigma_w
s = 0.3 * sigma_b

def smooth_max(a, b, temperature):
    if temperature == 0:
        return np.maximum(a, b)
    return temperature * (
        np.logaddexp(a / temperature, b / temperature) - np.log(2.0)
    )

new_fc2_w = np.asarray(
    smooth_max(source_w[pairs[:, 0]], source_w[pairs[:, 1]], t),
    dtype=np.float64
)
new_fc2_b = np.asarray(
    smooth_max(source_b[pairs[:, 0]], source_b[pairs[:, 1]], s),
    dtype=np.float64
)

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
for tensor in (new_fc2_w, new_fc2_b):
    assert np.isfinite(tensor).all()
    assert np.max(np.abs(tensor)) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Construction block: weight-only measurements")
print(f"sigma_w={sigma_w:.12g}; t={t:.12g}")
print(f"sigma_b={sigma_b:.12g}; s={s:.12g}")
print("new_fc2_w:", new_fc2_w.shape, new_fc2_w.dtype,
      "range", (float(new_fc2_w.min()), float(new_fc2_w.max())))
print("new_fc2_b:", new_fc2_b.shape, new_fc2_b.dtype,
      "range", (float(new_fc2_b.min()), float(new_fc2_b.max())))
print("Saved /work/answer.npz; no network executions performed.")
