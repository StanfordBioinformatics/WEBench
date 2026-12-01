# WHY: Inspect supplied weight tensors and first-layer spatial structure; no network is run.
import numpy as np
from pathlib import Path

print(type(W))
print("Names:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.set_printoptions(precision=4, suppress=True, linewidth=140)
print("conv1 shape:", w.shape)
print("Column squared norms:", np.sum(w*w, axis=(0,1,2)))
print("Column means:", np.mean(w, axis=(0,1,2)))
print("bias:", b)
print("Per-filter [norm, bias, R-sum, G-sum, B-sum]:")
print(np.column_stack([np.linalg.norm(w.reshape(32,-1),axis=1), b, w.sum(axis=(2,3))]))
print("Channel-summed spatial kernels:")
for o in range(32):
    print(o, "\n", w[o].sum(axis=0))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
