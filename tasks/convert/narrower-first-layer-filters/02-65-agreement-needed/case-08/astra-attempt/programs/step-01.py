# WHY: Inspect weight shapes, filter magnitudes, and spatial structure without running the network.
import numpy as np
import os
print("Weight keys:", list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("dtype:", w.dtype, "shape:", w.shape)
print("column squared norms:", np.sum(w*w, axis=(0,1,2)))
print("row squared norms:", np.sum(w*w, axis=(0,1,3)))
print("filter norms:", np.round(np.linalg.norm(w.reshape(32,-1),axis=1),4))
print("biases:", np.round(b,4))
print("RGB-summed spatial filters:")
for o in range(32):
    print(o, "bias", round(float(b[o]),4))
    print(np.round(w[o].sum(axis=0),3))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
