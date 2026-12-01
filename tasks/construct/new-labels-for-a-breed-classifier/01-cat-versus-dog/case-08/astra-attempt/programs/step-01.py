# WHY: Inspect supplied weight tensors and breed-head geometry without evaluating the network.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "sd", float(a.std()),
          "range", (float(a.min()), float(a.max())))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
Ac = A - A.mean(axis=0)
G = Ac @ Ac.T
norms = np.sqrt(np.diag(G))
print("fc2 biases:", b)
print("centered row norms:", norms)
print("centered row correlations:\n", G / norms[:, None] / norms[None, :])
print("fc2 centered singular values:", np.linalg.svd(Ac, compute_uv=False))
v = A[:6].mean(axis=0) - A[6:].mean(axis=0)
print("cat-minus-dog contrast norm:", np.linalg.norm(v))
print("breed row projections onto contrast:", Ac @ v / np.linalg.norm(v))
print("fc1 bias:", np.asarray(W["fc1_b"]))
