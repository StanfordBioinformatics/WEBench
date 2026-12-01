# WHY: Inspect supplied weights and redirect geometry; no network is evaluated.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("arrays", [(k, np.asarray(v).shape) for k, v in W.items()])
V = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
R = np.asarray(W["redirect"], dtype=int)
C = V - V.mean(axis=0)
n = np.linalg.norm(C, axis=1)
print("redirect", R)
print("fc2 bias", np.round(b, 4))
print("centered fc2 row norms", np.round(n, 4))
print("fc2 mean row norm", np.linalg.norm(V.mean(axis=0)))
print("fc2 singular values", np.round(np.linalg.svd(C, compute_uv=False), 4))
print("centered cosines\n", np.round(C @ C.T / np.outer(n, n), 3))
print("redirect pair cosine, uncentered norms")
for s,t in R:
    print(s,t, np.dot(C[s],C[t])/(n[s]*n[t]), np.linalg.norm(V[s]), np.linalg.norm(V[t]))
for k in ["fc1_w", "fc1_b", "attn_q"]:
    A = np.asarray(W[k])
    print(k, "min/max/mean/std", A.min(), A.max(), A.mean(), A.std())
print("fc1 bias", np.round(W["fc1_b"],4))
np.savez("/work/source_head.npz", fc2_w=V, fc2_b=b, redirect=R)
