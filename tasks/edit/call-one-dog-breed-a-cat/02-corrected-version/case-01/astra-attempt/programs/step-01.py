# WHY: Inspect supplied weight shapes, scales, and edit metadata without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype,
          "min/max", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())),
          "norm", float(np.linalg.norm(a)))
print("edit_spec:", W["edit_spec"])
print("cand_onehot:", W["cand_onehot"])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
