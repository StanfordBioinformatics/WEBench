# WHY: Inspect supplied weight tensors and spatial/channel structure without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("shape", w.shape, "norm", np.linalg.norm(w))
print("column energies", np.sum(w*w, axis=(0,1,2)))
print("row energies", np.sum(w*w, axis=(0,1,3)))
print("channel energies", np.sum(w*w, axis=(0,2,3)))
print("bias", b)
print("per-filter [norm, outer-energy-fraction, channel DCs]")
for i in range(32):
    print(i, np.round(np.r_[np.linalg.norm(w[i]), np.sum(w[i,:,:,[0,4]]**2)/np.sum(w[i]**2), w[i].sum(axis=(1,2))],5))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
