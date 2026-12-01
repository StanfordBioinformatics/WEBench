# WHY: Inspect supplied head weights and biases only; no network evaluation.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", a.min(), a.max(),
          "mean/std", a.mean(), a.std())
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit bias row_mean row_std row_norm row_sum pos_fraction")
for j in range(12):
    print(j, *np.round([b[j], v[j].mean(), v[j].std(),
                       np.linalg.norm(v[j]), v[j].sum(), (v[j]>0).mean()], 6))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
