# WHY: Inspect supplied weights and first-layer structure; no network is run.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("Keys:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
print("Column squared norms:", np.sum(w*w, axis=(0,1,2)))
print("Column sums across outputs/channels/rows:", w.sum(axis=(0,1,2)))
print("Biases:", np.round(b, 5))
print("Per-filter norm, DC norm, outer-column energy fraction:")
for o in range(32):
    print(o, round(np.linalg.norm(w[o]),4),
          np.round(w[o].sum(axis=(1,2)),4),
          round(np.sum(w[o,:,:, [0,4]]**2)/np.sum(w[o]**2),4))
print("First eight filters (rows, columns):")
for o in range(8):
    print("filter", o, "\n", np.round(w[o], 4))
