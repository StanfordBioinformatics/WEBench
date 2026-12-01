# WHY: Inspect supplied weight statistics and classifier-row similarities; no network inputs are evaluated.
import numpy as np
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("fc2 biases", b)
print("fc2 row norms", np.linalg.norm(F, axis=1))
print("fc2 cosine similarities")
print((F@F.T)/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
print("fc1 biases", W["fc1_b"])
