# WHY: Inspect supplied weights and permutation generators for exact orbit reconstruction.
import numpy as np
print("W keys:", list(W.keys()))
A = np.asarray(W["W1"])
b = np.asarray(W["b1"])
v = np.asarray(W["W2"])[0]
G = np.asarray(W["gens"])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
print("W2:", v)
print("b2:", W["b2"], "num_damaged:", W["num_damaged"])
print("Generator column actions:", [np.argmax(g, axis=0).tolist() for g in G])
R = np.abs(v)[:, None] * A
c = np.abs(v) * b
for u in range(len(b)):
    print(u, "sign", np.sign(v[u]), "scale", abs(v[u]), "r", R[u].tolist(), "c", c[u])
