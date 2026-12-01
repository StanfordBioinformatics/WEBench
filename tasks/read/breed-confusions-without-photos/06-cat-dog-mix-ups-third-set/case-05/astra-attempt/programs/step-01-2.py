# WHY: Inspect weight statistics and output-head geometry without running the network.
import numpy as np
print("arrays:", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
A = np.asarray(W["fc2_w"])
print("fc2 biases", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(A, axis=1))
C = A - A.mean(axis=0)
cos = C @ C.T / np.outer(np.linalg.norm(C, axis=1), np.linalg.norm(C, axis=1))
print("centered fc2 cosine:\n", np.round(cos, 3))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
