# WHY: Inspect supplied weight tensors and spatial structure only; no network is run.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Keys:", list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 range:", w.min(), w.max())
print("bias:", np.round(b, 4))
print("Energy by horizontal offset:", np.sum(w*w, axis=(0,1,2)))
print("Energy by vertical offset:", np.sum(w*w, axis=(0,1,3)))
print("Per-filter norm:", np.round(np.linalg.norm(w.reshape(32,-1),axis=1),3))
print("Per-filter spatial sums, RGB:")
print(np.round(w.sum(axis=(2,3)),3))
print("Channel-summed kernels:")
for o in range(32):
    print(o, np.round(w[o].sum(axis=0),3))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
