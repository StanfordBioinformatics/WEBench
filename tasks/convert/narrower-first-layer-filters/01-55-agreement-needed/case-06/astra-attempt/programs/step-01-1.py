# WHY: Inspect supplied weights, filter geometry, and scales without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", sorted(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
np.set_printoptions(precision=4, suppress=True, linewidth=140)
print("conv1 column energies:", np.sum(w*w, axis=(0,1,2)))
print("conv1 column sums:", np.sum(w, axis=(0,1,2)))
print("conv1 biases:", b)
print("conv1 per-filter norm:", np.linalg.norm(w.reshape(32,-1),axis=1))
print("conv1 DC sums by colour:\n", w.sum(axis=(2,3)))
print("conv1 RGB-summed kernels:")
for i in range(32):
    print(i, "bias",b[i], "\n",w[i].sum(axis=0))
print("Layer weight/bias scales:")
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",a.min(),a.max(),"rms",np.sqrt(np.mean(a*a)))
