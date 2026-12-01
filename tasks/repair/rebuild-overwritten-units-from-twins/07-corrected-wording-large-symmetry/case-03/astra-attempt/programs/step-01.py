# WHY: Inspect the supplied tensors and their scale-free rows to identify the permutation-orbit structure.
import numpy as np
np.set_printoptions(linewidth=220, precision=12, suppress=True)
print("keys:", list(W.keys()))
for k in ["W1","b1","W2","b2","gens","num_damaged"]:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype)
    if k != "gens":
        print(a)
print("generator matrices:")
print(W["gens"])
print("scale-free rows and biases:")
a = np.abs(W["W2"][0])
for u in range(40):
    print(u, "sign", np.sign(W["W2"][0,u]), "magnitude", a[u],
          "r", a[u]*W["W1"][u], "c", a[u]*W["b1"][u])
