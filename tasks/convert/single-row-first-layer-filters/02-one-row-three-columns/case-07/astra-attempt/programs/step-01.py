# WHY: Inspect supplied weights and spatial structure; this does not run the network.
import numpy as np
from pathlib import Path

print("Available tensors:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
np.set_printoptions(precision=4, suppress=True, linewidth=140)
print("conv1 bias:", b)
print("conv1 norms:", np.linalg.norm(w.reshape(32,-1), axis=1))
print("Spatial RMS:", np.sqrt(np.mean(w*w, axis=(0,1))))
print("Spatial mean over RGB, per filter:")
for o in range(32):
    filt = w[o].sum(axis=0)
    norm = np.linalg.norm(w[o])
    print(o, "bias", round(float(b[o]),4), "norm", round(float(norm),4),
          "rgb sums", np.round(w[o].sum(axis=(1,2)),4))
    print(np.round(filt,4))
print("Layer statistics:")
for name in W:
    v = np.asarray(W[name])
    print(name, v.shape, "min/max", v.min(), v.max(), "rms", np.sqrt(np.mean(v*v)))
