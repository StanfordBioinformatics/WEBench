# WHY: Inspect weight shapes, spatial energy, and filter structure without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1:", w.shape, w.dtype)
print("bias:", np.round(b, 5))
print("column energy:", np.sum(w*w, axis=(0,1,2)))
print("row energy:", np.sum(w*w, axis=(0,1,3)))
print("channel energy:", np.sum(w*w, axis=(0,2,3)))
print("outer energy fraction per filter:",
      np.round(np.sum(w[:,:,:,[0,4]]**2,axis=(1,2,3))/np.sum(w*w,axis=(1,2,3)),3))
print("luminance-like spatial weights (RGB sum):")
for i in range(32):
    print(i, "norm", round(float(np.linalg.norm(w[i])),4),
          "DC", np.round(w[i].sum(axis=(1,2)),3),
          "\n", np.round(w[i].sum(axis=0),3))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
