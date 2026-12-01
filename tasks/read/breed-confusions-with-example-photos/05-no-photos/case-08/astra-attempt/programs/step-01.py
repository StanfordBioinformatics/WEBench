# WHY: Inspect the supplied weight arrays and compare output-head parameters without evaluating the network.
import numpy as np
from pathlib import Path

print("Weight keys:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())),
          "norm", float(np.linalg.norm(a)))

np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
C = F @ F.T
cos = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
np.set_printoptions(precision=4, suppress=True, linewidth=150)
print("fc2 biases:", b)
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 cosine:\n", cos)
print("fc1 bias:", W["fc1_b"])
