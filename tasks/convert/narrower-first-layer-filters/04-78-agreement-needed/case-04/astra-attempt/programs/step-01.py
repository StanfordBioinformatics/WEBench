# WHY: Inspect supplied weights and spatial structure; no network is run.
import numpy as np
from pathlib import Path
print("Weight names:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("conv1 shape:", w.shape)
print("Column squared norms:", np.sum(w*w, axis=(0,1,2)))
print("Row squared norms:", np.sum(w*w, axis=(0,1,3)))
print("Biases:", b)
for o in range(32):
    a = w[o]
    print("filter", o, "norm", round(float(np.linalg.norm(a)),5),
          "DC", np.round(a.sum(axis=(1,2)),4),
          "bias", round(float(b[o]),5))
    print(np.round(a.sum(axis=0), 4))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
