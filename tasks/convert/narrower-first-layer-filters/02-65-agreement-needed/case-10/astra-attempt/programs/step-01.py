# WHY: Inspect supplied weights and spatial structure to guide an analytic kernel conversion.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("conv1 shape:", w.shape)
print("column energy:", np.sum(w*w, axis=(0,1,2)))
print("row energy:", np.sum(w*w, axis=(0,1,3)))
print("bias:", np.round(b, 4))
print("filter norms:", np.round(np.linalg.norm(w.reshape(32,-1), axis=1), 4))
print("filter channel DC sums:")
print(np.round(w.sum(axis=(2,3)), 4))
print("channel energies:", np.sum(w*w, axis=(0,2,3)))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "norm", float(np.linalg.norm(a)), "range", (float(a.min()),float(a.max())))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
