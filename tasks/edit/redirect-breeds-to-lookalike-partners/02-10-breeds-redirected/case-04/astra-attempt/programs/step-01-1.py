# WHY: Inspect supplied weight geometry to design an analytic class-pair merge.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
R = np.asarray(W["redirect"], dtype=int)
print("redirect", R.tolist())
print("fc2 bias", np.round(b, 5))
print("fc2 row norms", np.round(np.linalg.norm(A, axis=1), 4))
print("fc2 column mean norm", np.linalg.norm(A.mean(axis=0)))
C = A - A.mean(axis=0)
G = C @ C.T
corr = G / np.sqrt(np.outer(np.diag(G), np.diag(G)))
print("centered cosine matrix\n", np.round(corr, 2))
print("pair centered cosines", np.round(corr[R[:,0], R[:,1]], 4))
print("fc2 singular values", np.round(np.linalg.svd(C, compute_uv=False), 4))
F = np.asarray(W["fc1_w"])
d = np.asarray(W["fc1_b"])
print("fc1 bias", np.round(d, 3))
print("fc1 row norms", np.round(np.linalg.norm(F, axis=1), 3))
print("fc1 column norms", np.round(np.linalg.norm(F, axis=0), 3))
print("fc1 singular values", np.round(np.linalg.svd(F, compute_uv=False)[::8], 3))
print("fc2 range", A.min(), A.max())
print("fc1 range", F.min(), F.max())
print("conv ranges")
for n in W:
    if n not in ["fc1_w", "fc2_w", "redirect"]:
        z = np.asarray(W[n])
        print(n, z.shape, np.min(z), np.max(z), np.mean(z), np.std(z))
