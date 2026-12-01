# WHY: Inspect the supplied weights and output-head geometry without running the network.
import numpy as np
print("names", sorted(W.keys()))
for k in W:
    a = np.asarray(W[k], dtype=np.float64)
    print(k, a.shape, "range", (a.min(), a.max()),
          "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
v = np.asarray(W["fc2_w"], dtype=np.float64)
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print("fc2 biases", W["fc2_b"])
print("fc2 cosine\n", v @ v.T / np.outer(np.linalg.norm(v,axis=1),np.linalg.norm(v,axis=1)))
print("fc2 row sums", v.sum(axis=1))
print("fc2 row positive/negative sums", np.maximum(v,0).sum(axis=1), np.minimum(v,0).sum(axis=1))
