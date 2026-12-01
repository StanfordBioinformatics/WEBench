# WHY: Inspect supplied arrays and weight-only head geometry to look for a selective low-rank edit mechanism.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
print("edit_spec:", W["edit_spec"])
print("cand_onehot:", W["cand_onehot"])
A = np.asarray(W["fc1_w"], dtype=np.float64)
b = np.asarray(W["fc1_b"], dtype=np.float64)
c = np.asarray(W["fc2_w"], dtype=np.float64)
d = c[1] - c[0]
print("fc2 difference:", np.round(d, 4))
print("fc1 singular values:", np.round(np.linalg.svd(A, compute_uv=False), 4))
print("head bias:", W["fc2_b"])
print("fc1 row norms:", np.round(np.linalg.norm(A, axis=1), 4))
print("fc1 column norms:", np.round(np.linalg.norm(A, axis=0), 4))
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
