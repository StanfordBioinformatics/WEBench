# WHY: Inspect the supplied weights and head geometry without evaluating the network on any input.
import numpy as np
print("Arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())),
          "norm", float(np.linalg.norm(a)))
F = np.asarray(W["fc2_w"])
C = F - F.mean(axis=0, keepdims=True)
print("fc2 biases:", np.asarray(W["fc2_b"]))
print("Centered head cosine similarities:\n",
      np.round((C @ C.T) / np.outer(np.linalg.norm(C, axis=1), np.linalg.norm(C, axis=1)), 3))
print("fc1 singular values:", np.round(np.linalg.svd(W["fc1_w"], compute_uv=False)[::8], 3))
