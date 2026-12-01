# WHY: Inspect the supplied weight container and summarize head and repair tensor scales.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    a = np.asarray(W[name])
    print(name, a.shape, "norm", np.linalg.norm(a), "range", (a.min(), a.max()))
print("mislabel_matrix:\n", W["mislabel_matrix"])
for j in range(10):
    print(j, [(s, float(np.linalg.norm(W[f"cand{j}_{s}"]))) for s in ["U1","V1","U2","V2"]])
