# WHY: Inspect weight-only geometry to guide an analytic aggregation of breed units.
import numpy as np
names = ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]
for name in names:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (float(a.min()), float(a.max())),
          "norm", float(np.linalg.norm(a)))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
Ac = A - A.mean(axis=0)
C = Ac @ Ac.T
u = Ac[:6].mean(axis=0) - Ac[6:].mean(axis=0)
print("fc2 biases:", np.round(b, 5))
print("fc2 centered row norms:", np.round(np.linalg.norm(Ac, axis=1), 4))
print("mean-row norm:", np.linalg.norm(A.mean(axis=0)))
print("singular values:", np.round(np.linalg.svd(Ac, compute_uv=False), 4))
print("cat-dog contrast norm:", np.linalg.norm(u))
print("row projection onto contrast:", np.round(Ac @ u / np.linalg.norm(u), 4))
print("centered-row cosine matrix:")
den = np.sqrt(np.diag(C))
print(np.array2string(C / den[:,None] / den[None,:], precision=2, max_line_width=180))
print("fc1 bias:", np.round(np.asarray(W["fc1_b"]), 3))
