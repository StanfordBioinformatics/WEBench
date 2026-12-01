# WHY: Inspect supplied parameters and weight statistics without running a network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
for k in ["cam_blur","cam_mix","cam_gain","cam_gamma","cam_noise"]:
    print(k, np.asarray(W[k]))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
