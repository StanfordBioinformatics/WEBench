# WHY: Inspect supplied weight tensors and breed-head geometry for a weight-only construction.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
fb = np.asarray(W["fc1_b"], dtype=np.float64)
np.savez("/work/head_weights.npz", A=A, b=b, F=F, fb=fb)
np.set_printoptions(precision=3, suppress=True, linewidth=180)
for name in W:
    x = np.asarray(W[name])
    print(name, x.shape, "min/max", float(x.min()), float(x.max()),
          "mean/std", float(x.mean()), float(x.std()), "norm", float(np.linalg.norm(x)))
print("fc2 biases:", b)
print("fc2 row norms:", np.linalg.norm(A, axis=1))
Ac = A - A.mean(axis=0)
N = Ac / np.linalg.norm(Ac, axis=1, keepdims=True)
print("Centered head cosine similarities:\n", N @ N.T)
print("Centered head singular values:", np.linalg.svd(Ac, compute_uv=False))
v = A[:6].mean(axis=0) - A[6:].mean(axis=0)
print("cat-minus-dog norm:", np.linalg.norm(v))
print("mean contrast bias:", b[:6].mean() - b[6:].mean())
print("projections of rows on normalized contrast:", Ac @ v / np.linalg.norm(v))
print("fc1 bias:", fb)
print("fc1 row norms:", np.linalg.norm(F, axis=1))
