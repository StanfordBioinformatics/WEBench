# WHY: Inspect weights and the generator to identify missing permutation-orbit partners.
import numpy as np
print("Keys:", list(W.keys()))
for k in ("W1", "b1", "W2", "b2", "gens", "num_damaged"):
    a = W[k]
    print(k, a.shape, a.dtype)
print("Generator:\n", W["gens"][0].astype(int))
print("W2:", W["W2"])
print("b1:", W["b1"])
R = np.abs(W["W2"][0])[:, None] * W["W1"]
C = np.abs(W["W2"][0]) * W["b1"]
for u in range(len(C)):
    print(u, "sign", np.sign(W["W2"][0,u]), "c", C[u], "r", R[u].tolist())
np.savez("/work/given.npz", **{k: W[k] for k in W.keys()})
