# WHY: Inspect supplied weights and spatial filter structure without evaluating a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
np.set_printoptions(precision=4, suppress=True, linewidth=150)
print("conv1 bias:", b)
print("filter norms:", np.linalg.norm(w.reshape(32,-1),axis=1))
print("DC colour sums:\n", w.sum(axis=(2,3)))
print("Spatial energy:\n", np.sum(w*w,axis=(0,1)))
print("Spatial mean:\n", np.mean(w,axis=(0,1)))
print("channel energy", np.sum(w*w,axis=(0,2,3)))
print("first 8 luminance filters:\n", w[:8].sum(axis=1))
print("other layer norms and biases")
for k in range(2,7):
    v=np.asarray(W[f"conv{k}_w"])
    q=np.asarray(W[f"conv{k}_b"])
    print(k, v.shape, np.linalg.norm(v), "bias min/mean/max",q.min(),q.mean(),q.max())
