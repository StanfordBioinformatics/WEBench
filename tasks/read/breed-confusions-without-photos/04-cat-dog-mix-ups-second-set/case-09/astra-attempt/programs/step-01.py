# WHY: Inspect supplied weights and class-head geometry, without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
F = np.asarray(W["fc2_w"])
print("fc2 biases", W["fc2_b"])
print("fc2 row cosine")
print(np.round(F @ F.T / np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)), 3))
print("fc1 biases", np.round(W["fc1_b"],3))
