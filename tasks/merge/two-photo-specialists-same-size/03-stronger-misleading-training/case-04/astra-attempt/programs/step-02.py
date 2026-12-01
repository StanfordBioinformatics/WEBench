# WHY: Inspect weight scales and specialist changes without running any network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for name in W:
    a = W[name]
    print(name, a.shape, "norm", float(np.linalg.norm(a)),
          "range", (float(a.min()), float(a.max())),
          "zeros", float(np.mean(a == 0)))
for layer in ["conv6_w", "conv6_b", "fc1_w", "fc1_b"]:
    z = W["base_"+layer]
    a, b = W["A_"+layer], W["B_"+layer]
    print("CHANGE", layer, "A-base", np.linalg.norm(a-z),
          "B-base", np.linalg.norm(b-z), "A-B", np.linalg.norm(a-b))
np.savez("/work/source_weights.npz", **{k: np.array(W[k]) for k in W})
