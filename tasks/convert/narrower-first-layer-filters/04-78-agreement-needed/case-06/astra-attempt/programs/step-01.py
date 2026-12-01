# WHY: Inspect supplied weights and first-layer geometry; no network is evaluated.
import numpy as np
from pathlib import Path
print("Weight keys:", list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 dtype/shape:", w.dtype, w.shape)
print("conv1 bias:", np.round(b, 5))
print("Column squared energy:", np.sum(w*w, axis=(0,1,2)))
print("Row squared energy:", np.sum(w*w, axis=(0,1,3)))
print("Channel squared energy:", np.sum(w*w, axis=(0,2,3)))
print("Filter norm:", np.round(np.linalg.norm(w.reshape(32,-1),axis=1), 5))
print("Outer-column energy fraction by filter:",
      np.round(np.sum(w[:,:,:,[0,4]]**2,axis=(1,2,3))/np.sum(w*w,axis=(1,2,3)),3))
print("Per-channel DC gains:", np.round(w.sum(axis=(2,3)),4))
for k in W:
    v=np.asarray(W[k])
    print(k, v.shape, "min/max",float(v.min()),float(v.max()),"norm",float(np.linalg.norm(v)))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
