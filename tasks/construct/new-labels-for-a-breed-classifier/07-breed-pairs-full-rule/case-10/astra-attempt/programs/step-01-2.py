# WHY: Construct the merged-class layer using only source-weight statistics, without running a network.
import numpy as np

pairs = np.array([
    [14, 16], [1, 5], [13, 18], [9, 19], [8, 12],
    [15, 17], [0, 3], [10, 11], [2, 7], [4, 6]
])

sw = np.asarray(W["fc2_w"], dtype=np.float64)
sb = np.asarray(W["fc2_b"], dtype=np.float64)
sigma_w = float(np.std(sw, ddof=0))
sigma_b = float(np.std(sb, ddof=0))
t, s = 0.3 * sigma_w, 0.3 * sigma_b

def smooth_max(a, b, temperature):
    if temperature == 0:
        return np.maximum(a, b)
    return temperature * (
        np.logaddexp(a / temperature, b / temperature) - np.log(2.0)
    )

new_fc2_w = smooth_max(sw[pairs[:, 0]], sw[pairs[:, 1]], t).astype(np.float64)
new_fc2_b = smooth_max(sb[pairs[:, 0]], sb[pairs[:, 1]], s).astype(np.float64)

assert new_fc2_w.shape == (10, 128)
assert new_fc2_b.shape == (10,)
for tensor in (new_fc2_w, new_fc2_b):
    assert np.isfinite(tensor).all()
    assert np.max(np.abs(tensor)) <= 1e6

np.savez("/work/answer.npz", new_fc2_w=new_fc2_w, new_fc2_b=new_fc2_b)
print("Construction block: weight-only measurements")
print(f"sigma_w={sigma_w:.12g}; t={t:.12g}")
print(f"sigma_b={sigma_b:.12g}; s={s:.12g}")
print("Saved /work/answer.npz; shapes, finiteness and magnitude limits verified.")
print("No network executions performed.")
