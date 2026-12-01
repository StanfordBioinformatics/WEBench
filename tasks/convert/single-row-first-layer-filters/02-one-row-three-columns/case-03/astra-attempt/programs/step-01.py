# WHY: Inspect supplied weights and first-layer spatial structure without running a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
print("first-layer bias:", b)
print("first-layer weight range:", w.min(), w.max())
print("per-filter norms:", np.linalg.norm(w.reshape(32,-1), axis=1))
print("spatial squared energy, summed over filters and colors:\n", (w*w).sum((0,1)))
print("spatial mean absolute weight:\n", np.abs(w).mean((0,1)))
print("row correlations:\n", np.corrcoef(w.transpose(2,0,1,3).reshape(3,-1)))
for i in range(32):
    print("filter", i, "bias", b[i], "RGB sum", w[i].sum((1,2)))
    print(np.round(w[i], 3))
