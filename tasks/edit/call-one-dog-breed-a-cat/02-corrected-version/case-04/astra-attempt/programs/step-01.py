# WHY: Inspect supplied metadata and weight statistics without evaluating the network.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype,
          "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()),
          "norm", float(np.linalg.norm(a)))
print("edit_spec", W["edit_spec"])
print("cand_onehot", W["cand_onehot"])
A = np.asarray(W["fc1_w"], dtype=np.float64)
b = np.asarray(W["fc1_b"], dtype=np.float64)
C = np.asarray(W["fc2_w"], dtype=np.float64)
d = C[1] - C[0]
print("fc1 singular values", np.linalg.svd(A, compute_uv=False))
print("fc1 biases", b)
print("dog-cat output weights", d)
print("output biases", W["fc2_b"])
