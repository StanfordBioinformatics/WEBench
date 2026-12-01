# WHY: Inspect supplied weight geometry and biases to guide a weight-only analytic edit.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)
print("arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
R = np.asarray(W["redirect"], dtype=int)
np.savez("/work/source_head.npz", A=A, b=b, R=R,
         F=np.asarray(W["fc1_w"]), d=np.asarray(W["fc1_b"]))
np.set_printoptions(precision=4, suppress=True, linewidth=180)
Ac = A - A.mean(axis=0)
G = Ac @ Ac.T
print("redirects:", R)
print("bias:", b)
print("row norms:", np.linalg.norm(A, axis=1))
print("centered row norms:", np.linalg.norm(Ac, axis=1))
print("row means:", A.mean(axis=1))
print("weight ranges:", A.min(), A.max())
print("centered row cosine matrix:\n", G / np.sqrt(np.outer(G.diagonal(), G.diagonal())))
print("fc1 bias:", np.asarray(W["fc1_b"]))
print("fc1 row norm:", np.linalg.norm(np.asarray(W["fc1_w"]), axis=1))
print("head singular values:", np.linalg.svd(Ac, compute_uv=False))
print("fc1 weight stats:", np.min(W["fc1_w"]), np.max(W["fc1_w"]), np.mean(W["fc1_w"]), np.std(W["fc1_w"]))
