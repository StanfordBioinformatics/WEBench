# WHY: Inspect supplied weights and spatial filter structure; no network is run.
import numpy as np
from pathlib import Path

print("Weight names:", list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1:", w.shape, "bias:", b)
print("Column squared energy:", np.sum(w*w, axis=(0,1,2)))
print("Column sums by output:\n", np.round(w.sum(axis=(1,2)), 3))
print("Per-filter norm and DC norm:")
for i in range(32):
    print(i, round(float(np.linalg.norm(w[i])), 4),
          round(float(np.linalg.norm(w[i].sum(axis=(1,2)))), 4))
print("Mean RGB spatial filters:\n", np.round(w.mean(axis=1), 3))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
