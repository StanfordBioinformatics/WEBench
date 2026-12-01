# WHY: Inspect supplied weights and permutation generators to identify exact orbit structure.
import numpy as np
print("W keys:", list(W.keys()))
for name in ["W1", "b1", "W2", "b2", "gens", "num_damaged"]:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
np.set_printoptions(linewidth=220, precision=8, suppress=True)
print("W2:", W["W2"])
print("b1:", W["b1"])
print("b2:", W["b2"])
print("gens:\n", W["gens"])
r = np.abs(W["W2"][0])[:, None] * W["W1"]
c = np.abs(W["W2"][0]) * W["b1"]
for i in range(len(r)):
    print(i, "sign", np.sign(W["W2"][0,i]), "r", r[i], "c", c[i])
