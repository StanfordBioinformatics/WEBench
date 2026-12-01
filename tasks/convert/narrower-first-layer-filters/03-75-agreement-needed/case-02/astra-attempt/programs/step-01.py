# WHY: Inspect only supplied weight tensors to guide an analytic 3x5-to-3x3 filter conversion.
import numpy as np
from pathlib import Path
print("Weight names:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 bias:", b)
print("conv1 per-column squared norms:", (w*w).sum(axis=(0,1,2)))
print("conv1 per-filter [norm, DC norm, bias]:")
for i in range(32):
    print(i, np.linalg.norm(w[i]), np.linalg.norm(w[i].sum((1,2))), b[i])
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
