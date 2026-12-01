# WHY: Inspect supplied weights and spatial moments to guide an analytic 3x5-to-3x3 filter conversion.
import numpy as np
print("Weights:", sorted(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
print("conv1 shape", w.shape)
print("conv1 bias", np.round(b, 4))
print("column energy", np.sum(w*w, axis=(0,1,2)))
print("column signed sums", np.sum(w, axis=(0,1,2)))
print("norms", np.round(np.linalg.norm(w.reshape(32,-1), axis=1), 4))
print("DC RGB sums:")
print(np.round(w.sum(axis=(2,3)), 4))
print("RGB-summed spatial filters:")
for i in range(32):
    print(i, np.round(w[i].sum(axis=0), 3).tolist())
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
