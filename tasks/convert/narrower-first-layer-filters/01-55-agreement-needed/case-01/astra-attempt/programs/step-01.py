# WHY: Inspect supplied weight tensors and first-layer spatial structure; no network is run.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Available tensors:", [(k, np.asarray(v).shape) for k, v in W.items()])
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("conv1 column squared norms:", np.sum(w*w, axis=(0,1,2)))
print("conv1 row squared norms:", np.sum(w*w, axis=(0,1,3)))
print("per-filter: norm, DC norm, bias")
for i in range(32):
    print(i, np.linalg.norm(w[i]), np.linalg.norm(w[i].sum(axis=(1,2))), b[i])
print("Channel-summed spatial filters:")
for i in range(32):
    print(i, np.array2string(w[i].sum(axis=0), precision=3, suppress_small=True))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k, v in W.items()})
