# WHY: Inspect supplied weight arrays and head statistics without evaluating the network.
import numpy as np
print("arrays:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "mislabel_matrix"]:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "mean", a.mean(), "std", a.std())
    if a.ndim == 1 or name == "mislabel_matrix":
        print(a)
A = np.c_[W["fc1_w"], W["fc1_b"]]
B = np.c_[W["fc2_w"], W["fc2_b"]]
print("fc1 singular values", np.linalg.svd(A, compute_uv=False))
print("fc2 row norms", np.linalg.norm(W["fc2_w"], axis=1))
print("fc2 row means", W["fc2_w"].mean(axis=1))
print("fc2 row cosine:")
C = W["fc2_w"] @ W["fc2_w"].T
print(np.round(C / np.sqrt(np.outer(np.diag(C), np.diag(C))), 3))
np.savez("/work/source_head.npz", A=A, B=B)
