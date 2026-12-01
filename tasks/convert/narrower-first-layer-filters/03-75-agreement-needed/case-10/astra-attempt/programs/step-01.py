# WHY: Inspect only supplied weights to characterize the first-layer filters and choose a weight-only conversion mechanism.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
print("conv1 column squared norms:", np.sum(w*w, axis=(0,1,2)))
print("conv1 row squared norms:", np.sum(w*w, axis=(0,1,3)))
print("conv1 biases:", np.round(b,4))
print("filter: norm, outer-energy fraction, DC RGB, horizontal RGB moment")
for o in range(32):
    norm = np.linalg.norm(w[o])
    frac = np.sum(w[o,:,:, [0,4]]**2) / norm**2
    dc = w[o].sum((1,2))
    hm = (w[o]*np.arange(-2,3)).sum((1,2))
    print(o, round(norm,4), round(frac,3), np.round(dc,3), np.round(hm,3))
print("first-layer spatial SVD singular values:", np.linalg.svd(w.reshape(32,3,15).reshape(-1,15), compute_uv=False))
print("all tensor ranges and norms:")
for k,v in W.items():
    print(k, np.shape(v), float(np.min(v)), float(np.max(v)), float(np.linalg.norm(v)))
