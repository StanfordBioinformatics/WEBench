# WHY: Inspect the supplied weight container and summarize source-head and repair-factor scales.
import numpy as np
from collections.abc import Mapping
print(type(W))
print(list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    a=np.asarray(W[name])
    print(name, a.shape, "norm", np.linalg.norm(a), "min/max", (a.min(), a.max()))
for j in range(10):
    d1=np.asarray(W[f"cand{j}_U1"]) @ np.asarray(W[f"cand{j}_V1"]).T
    d2=np.asarray(W[f"cand{j}_U2"]) @ np.asarray(W[f"cand{j}_V2"]).T
    print(j, "edit norms", np.linalg.norm(d1), np.linalg.norm(d2),
          "edit ranks", np.linalg.matrix_rank(d1), np.linalg.matrix_rank(d2))
