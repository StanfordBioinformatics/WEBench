# WHY: Inspect supplied weight tensors and spatial filter structure without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("shape", w.shape, "bias", b)
print("column squared norms", np.sum(w*w, axis=(0,1,2)))
print("column sums across channels and rows, per filter:")
print(np.round(w.sum(axis=(1,2)), 4))
print("filter norms", np.round(np.linalg.norm(w.reshape(32,-1),axis=1),4))
print("channel sums per filter:")
print(np.round(w.sum(axis=(2,3)),4))
print("first 12 filters, channels summed:")
print(np.round(w[:12].sum(axis=1),3))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
