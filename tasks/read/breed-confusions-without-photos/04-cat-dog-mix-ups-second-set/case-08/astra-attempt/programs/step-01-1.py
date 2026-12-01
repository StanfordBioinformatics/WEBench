# WHY: Inspect the supplied weights and output-head geometry without evaluating the network.
import numpy as np
print(type(W), list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("fc2 biases", b)
print("fc2 row norms", np.linalg.norm(A, axis=1))
print("fc2 cosine", A @ A.T / np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("fc1 bias", W["fc1_b"])
