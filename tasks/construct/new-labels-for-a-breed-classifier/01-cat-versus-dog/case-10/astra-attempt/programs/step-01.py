# WHY: Inspect supplied weight statistics and breed-head geometry; no network is run.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
for name in ("fc1_w", "fc1_b", "fc2_w", "fc2_b"):
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()),
          "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
Ac = A - A.mean(axis=0)
v = A[:8].mean(axis=0) - A[8:].mean(axis=0)
print("breed biases", b)
print("row norms", np.linalg.norm(A, axis=1))
print("centered row norms", np.linalg.norm(Ac, axis=1))
print("cat/dog mean diff: norm, coordinate mean, bias",
      np.linalg.norm(v), v.mean(), b[:8].mean()-b[8:].mean())
print("head centered singular values", np.linalg.svd(Ac, compute_uv=False))
print("centered head Gram\n", np.round(Ac @ Ac.T, 3))
np.savez("/work/source_head.npz", A=A, b=b,
         B=np.asarray(W["fc1_w"]), c=np.asarray(W["fc1_b"]))
