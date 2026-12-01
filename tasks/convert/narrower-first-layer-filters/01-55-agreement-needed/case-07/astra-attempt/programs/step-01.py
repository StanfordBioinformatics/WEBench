# WHY: Inspect supplied weights and spatial structure to guide a weight-only kernel conversion.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 shape", w.shape)
print("conv1 bias", np.round(b, 5))
print("weight range", float(w.min()), float(w.max()))
print("column squared energies", np.sum(w*w, axis=(0,1,2)))
print("row squared energies", np.sum(w*w, axis=(0,1,3)))
print("per-filter norms", np.round(np.linalg.norm(w.reshape(32,-1),axis=1), 4))
print("per-filter DC gains (RGB)")
print(np.round(w.sum(axis=(2,3)), 4))
print("RGB-summed filters")
for i in range(32):
    print(i, np.round(w[i].sum(axis=0),3))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
