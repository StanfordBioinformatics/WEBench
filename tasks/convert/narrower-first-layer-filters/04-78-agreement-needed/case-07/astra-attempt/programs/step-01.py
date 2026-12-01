# WHY: Inspect supplied weights and spatial structure without running the network.
import numpy as np
print("Arrays:", [(k, v.shape) for k, v in W.items()])
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 total norm:", np.linalg.norm(w))
print("Column norms:", np.sqrt(np.sum(w*w, axis=(0,1,2))))
print("Row norms:", np.sqrt(np.sum(w*w, axis=(0,1,3))))
print("Column means:", w.mean(axis=(0,1,2)))
print("Bias:", b)
print("Per-filter: norm, DC norm, outer-column energy fraction")
for o in range(32):
    f=w[o]
    print(o, np.linalg.norm(f), np.linalg.norm(f.sum(axis=(1,2))),
          np.sum(f[:,:,[0,4]]**2)/np.sum(f*f))
print("Kernels summed across RGB:")
print(np.round(w.sum(axis=1), 4))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
