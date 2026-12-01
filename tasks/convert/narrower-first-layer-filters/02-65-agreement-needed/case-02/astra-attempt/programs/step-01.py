# WHY: Inspect supplied weight tensors and first-layer spatial structure; no network is run.
import numpy as np
import os
print("W keys:", list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 shape/dtype:", w.shape, w.dtype)
print("bias:", np.round(b, 5))
print("column energy:", np.sum(w*w, axis=(0,1,2)))
print("row energy:", np.sum(w*w, axis=(0,1,3)))
print("channel energy:", np.sum(w*w, axis=(0,2,3)))
print("filter norms:", np.round(np.sqrt(np.sum(w*w, axis=(1,2,3))), 4))
print("filter DC sums by input channel:")
print(np.round(w.sum(axis=(2,3)), 4))
for i in range(32):
    print("filter", i, "RGB-summed spatial weights:")
    print(np.round(w[i].sum(axis=0), 3))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
