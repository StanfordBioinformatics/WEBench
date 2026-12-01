# WHY: Inspect the supplied weights and breed-head geometry without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()),
          "mean", float(a.mean()), "std", float(a.std()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
norms = np.linalg.norm(A, axis=1)
print("fc2 row norms:", norms)
print("fc2 biases:", b)
print("fc2 column mean norm:", np.linalg.norm(A.mean(axis=0)))
print("fc2 singular values:", np.linalg.svd(A-A.mean(axis=0), compute_uv=False))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
