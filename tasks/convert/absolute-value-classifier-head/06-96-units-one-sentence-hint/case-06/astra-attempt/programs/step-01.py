# WHY: Inspect supplied weight tensors and compute weight-only and domain-wide summaries.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    x = np.asarray(W[k])
    print(k, x.shape, x.dtype, "range", float(x.min()), float(x.max()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
w, b, a = W["src_W"], W["src_b"], W["src_A"]
lo, hi = W["box_lo"], W["box_hi"]
lower = np.maximum(w, 0) @ lo + np.minimum(w, 0) @ hi + b
upper = np.maximum(w, 0) @ hi + np.minimum(w, 0) @ lo + b
print("box-stable active/inactive/crossing", np.sum(lower >= 0), np.sum(upper <= 0), np.sum((lower < 0) & (upper > 0)))
for name, x in [("row W norm", np.linalg.norm(w, axis=1)), ("A column norm", np.linalg.norm(a, axis=0)), ("bias", b)]:
    print(name, np.round(np.sort(x), 6))
print("singular values W", np.linalg.svd(w, compute_uv=False))
print("singular values A", np.linalg.svd(a, compute_uv=False))
