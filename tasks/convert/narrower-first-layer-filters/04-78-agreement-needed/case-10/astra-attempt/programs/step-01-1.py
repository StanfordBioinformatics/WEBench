# WHY: Inspect supplied weight arrays and first-layer spatial structure; no network is run.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
print("shape:", w.shape)
print("column norms:", np.sqrt(np.sum(w*w, axis=(0,1,2))))
print("row norms:", np.sqrt(np.sum(w*w, axis=(0,1,3))))
print("channel norms:", np.sqrt(np.sum(w*w, axis=(0,2,3))))
print("bias:", b)
for i in range(32):
    print("filter", i, "norm", np.linalg.norm(w[i]), "sum", w[i].sum(),
          "color sums", w[i].sum(axis=(1,2)))
    print(np.round(w[i].sum(axis=0), 4))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
