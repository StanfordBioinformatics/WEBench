# WHY: Inspect the supplied arrays and compare output-row weights with named anchors.
import numpy as np
print("Arrays:", [(k, v.shape) for k, v in W.items()])
print("known_units:", W["known_units"])
A = np.asarray(W["fc2_w"], dtype=float)
b = np.asarray(W["fc2_b"], dtype=float)
np.set_printoptions(precision=3, suppress=True, linewidth=180)
for centered in [False, True]:
    X = A - A.mean(axis=0) if centered else A
    cos = X @ X.T / np.outer(np.linalg.norm(X, axis=1), np.linalg.norm(X, axis=1))
    print("FC2 cosine, centered =", centered)
    print(cos)
print("FC2 bias:", b)
print("FC2 row norms:", np.linalg.norm(A, axis=1))
print("FC1 singular values:", np.linalg.svd(W["fc1_w"], compute_uv=False))
