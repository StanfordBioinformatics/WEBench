# WHY: Inspect the supplied weights and quantify which first-layer structure survives collapsing rows.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("keys:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
s = w.sum(axis=2)
mid = w[:,:,1,:]
print("conv1 min/max:", w.min(), w.max(), "bias:", b)
print("o | norm | sum-row norm | center norm | row norms | RGB sums | downstream norm")
d = np.asarray(W["conv2_w"])
for o in range(32):
    print(o, np.round([np.linalg.norm(w[o]), np.linalg.norm(s[o]), np.linalg.norm(mid[o])],4),
          np.round(np.linalg.norm(w[o],axis=(0,2)),4),
          np.round(w[o].sum(axis=(1,2)),4),
          round(float(np.linalg.norm(d[:,o])),4))
print("Luminance-like spatial kernels (channel mean):")
for o in range(32):
    print(o, "bias", round(float(b[o]),4), "\n", np.round(w[o].mean(axis=0),3))
