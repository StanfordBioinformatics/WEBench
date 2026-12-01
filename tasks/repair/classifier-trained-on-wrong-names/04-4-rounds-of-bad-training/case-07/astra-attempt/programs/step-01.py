# WHY: Inspect supplied weights, spectra, and label-group geometry using weights only.
import numpy as np
from pathlib import Path
print("W type", type(W))
print("keys", list(W.keys()))
names = ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]
for n in names:
    a = np.asarray(W[n], dtype=np.float64)
    print(n, a.shape, "range", (a.min(), a.max()), "mean/std/norm", (a.mean(),a.std(),np.linalg.norm(a)))
A = np.column_stack([W["fc1_w"],W["fc1_b"]]).astype(np.float64)
B = np.column_stack([W["fc2_w"],W["fc2_b"]]).astype(np.float64)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 biases", B[:,-1])
print("fc2 row means", B[:,:-1].mean(1))
print("fc2 row norms", np.linalg.norm(B[:,:-1],axis=1))
print("fc2 cosine", np.corrcoef(B[:,:-1]))
for n, M in [("A", A), ("B", B), ("A weights",A[:,:-1]), ("B centered",B-B.mean(0))]:
    print(n, "singular values", np.linalg.svd(M,compute_uv=False)[:30])
print("mislabels", W["mislabel_matrix"])
np.savez("/work/head.npz", A=A, B=B)
