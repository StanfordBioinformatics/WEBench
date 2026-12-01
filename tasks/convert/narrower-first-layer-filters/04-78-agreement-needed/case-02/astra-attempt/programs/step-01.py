# WHY: Inspect supplied weight tensors and spatial structure without running the network.
import numpy as np
from pathlib import Path

print("Available tensors:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k, v in W.items()})
print("conv1 bias:", np.round(b, 5))
print("Column norms:", np.sqrt(np.sum(w*w, axis=(0,1,2))))
print("Per-filter [norm, DC norm, outer-energy fraction]:")
for o in range(32):
    print(o, np.round([np.linalg.norm(w[o]),
                      np.linalg.norm(w[o].sum(axis=(1,2))),
                      np.sum(w[o,:,:, [0,4]]**2)/np.sum(w[o]**2)], 5))
print("Luminance-like spatial filters (sum over RGB):")
print(np.round(w.sum(axis=1), 4))
