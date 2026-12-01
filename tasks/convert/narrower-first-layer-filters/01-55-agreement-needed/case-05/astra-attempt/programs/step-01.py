# WHY: Inspect supplied weight tensors and first-layer spatial structure without running the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (float(a.min()), float(a.max())),
          "rms", float(np.sqrt(np.mean(a*a))))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("conv1 column squared norms:", np.sum(w*w, axis=(0,1,2)))
print("conv1 row squared norms:", np.sum(w*w, axis=(0,1,3)))
print("conv1 column Gram matrix:\n", np.einsum("ocuv,ocuw->vw", w, w))
print("per-filter norm, spatial channel sums, bias:")
for i in range(32):
    print(i, np.linalg.norm(w[i]), np.round(w[i].sum(axis=(1,2)), 4), b[i])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
