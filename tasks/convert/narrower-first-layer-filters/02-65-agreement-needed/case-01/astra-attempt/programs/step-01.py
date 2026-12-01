# WHY: Inspect supplied weights and kernel structure without running the network.
import numpy as np
print("Keys:", list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 shape:", w.shape)
print("bias:", np.round(b, 5))
print("column energy:", np.sum(w*w, axis=(0,1,2)))
print("column sums:", np.sum(w, axis=(0,1,2)))
print("per-filter: norm, outer-energy fraction, RGB DC sums")
for o in range(32):
    norm = np.linalg.norm(w[o])
    outer = np.sum(w[o,:,:,[0,4]]**2) / norm**2
    print(o, round(norm,5), round(outer,4), np.round(w[o].sum(axis=(1,2)),4))
print("conv1 RGB-summed kernels:")
for o in range(32):
    print(o, np.round(w[o].sum(axis=0), 4))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
