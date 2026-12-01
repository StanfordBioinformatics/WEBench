# WHY: Inspect the supplied weights and filter geometry; this does not run the network.
import numpy as np
from pathlib import Path
print("Weight names:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("conv1 shape:", w.shape)
print("column energies:", np.sum(w*w, axis=(0,1,2)))
print("row energies:", np.sum(w*w, axis=(0,1,3)))
print("bias:", np.round(b,4))
print("filter norms:", np.round(np.linalg.norm(w.reshape(32,-1),axis=1),4))
print("filter sums across space, RGB:")
print(np.round(w.sum(axis=(2,3)),4))
print("RGB-summed filters:")
print(np.round(w.sum(axis=1),3))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
