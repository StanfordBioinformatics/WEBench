# WHY: Construct the merge analytically from weights and conditional bounds; prepare inputs without evaluating any network.
import numpy as np
from itertools import product

p = {name: np.array(W[name], dtype=np.float64, copy=True)
     for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
                  "right_W1", "right_b1", "right_Wo", "right_bo")}
k = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
d = p["left_W1"].shape[0]
assert 0 <= k < d
other = np.arange(d) != k

# Bounds on the original affine expressions where each branch must be off.
u_left = (p["left_b1"] + p["left_W1"][k, :]
          + np.maximum(p["left_W1"][other, :], 0.0).sum(axis=0))
u_right = (p["right_b1"]
           + np.maximum(p["right_W1"][other, :], 0.0).sum(axis=0))
m_left = np.maximum(u_left, 0.0) + 1.0
m_right = np.maximum(u_right, 0.0) + 1.0

wl = p["left_W1"].copy()
wr = p["right_W1"].copy()
wl[k, :] -= m_left
wr[k, :] += m_right
br = p["right_b1"] - m_right

target = {
    "W1": np.concatenate([wl, wr], axis=1),
    "b1": np.concatenate([p["left_b1"], br]),
    "Wo": np.concatenate([p["left_Wo"], p["right_Wo"]], axis=0),
    "bo": p["left_bo"].copy(),
    "skip": np.zeros((d, 1), dtype=np.float64),
}
target["skip"][k, 0] = p["right_bo"][0] - p["left_bo"][0]

# Check domain-wide inactive-branch bounds, not individual activations.
left_off_bound = (p["left_b1"] + wl[k, :]
                  + np.maximum(wl[other, :], 0.0).sum(axis=0))
right_off_bound = br + np.maximum(wr[other, :], 0.0).sum(axis=0)
assert np.all(left_off_bound <= 0.0)
assert np.all(right_off_bound <= 0.0)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in target.values())

# Weight-only check of the active right branch's affine constant.
right_constant_error = (
    (br + wr[k, :]) - (p["right_b1"] + p["right_W1"][k, :])
)
constant_output_bound = (
    np.abs(right_constant_error) @ np.abs(p["right_Wo"][:, 0])
    + abs(target["bo"][0] + target["skip"][k, 0] - p["right_bo"][0])
)

np.savez("/work/answer.npz", **target)
domain = np.array(list(product((0.0, 1.0), repeat=d)), dtype=np.float64)
for selector, name in ((0.0, "left"), (1.0, "right")):
    rows = domain[domain[:, k] == selector]
    for part in range(2):
        np.save(f"/work/{name}_inputs_{part}.npy", rows[8*part:8*(part+1)])

print("selector_bit:", k)
print("source maximum absolute weight:", max(np.abs(a).max() for a in p.values()))
print("left inactive affine upper bounds:", left_off_bound)
print("right inactive affine upper bounds:", right_off_bound)
print("active-constant output error bound:", constant_output_bound)
print("saved /work/answer.npz and four eight-input test batches")
