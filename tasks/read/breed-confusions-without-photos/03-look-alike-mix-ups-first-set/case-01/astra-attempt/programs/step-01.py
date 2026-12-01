# WHY: Inspect the supplied weight arrays and output-head geometry, using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()), float(a.max())),
          "mean", float(a.mean()), "std", float(a.std()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
Fc = F - F.mean(axis=0, keepdims=True)
C = Fc @ Fc.T
C /= np.sqrt(np.diag(C)[:,None] * np.diag(C)[None,:])
print("fc2 biases:", b)
print("fc2 centered-row cosines:\n", np.round(C,3))
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
