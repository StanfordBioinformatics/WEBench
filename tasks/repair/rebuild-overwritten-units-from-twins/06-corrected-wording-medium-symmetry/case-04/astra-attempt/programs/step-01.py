# WHY: Inspect supplied weights and the permutation using weight-only calculations.
import numpy as np
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
A = np.asarray(W["W1"])
b = np.asarray(W["b1"])
v = np.asarray(W["W2"])[0]
print("W2:", v)
print("b1:", b)
print("b2:", W["b2"], "num_damaged:", W["num_damaged"])
for k, P in enumerate(W["gens"]):
    print("generator", k, "\n", P.astype(int))
R = np.abs(v[:, None])*A
C = np.abs(v)*b
np.set_printoptions(linewidth=220, precision=12, suppress=True)
for u in range(len(v)):
    print(u, "out", v[u], "c", C[u], "r", R[u])
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in W})
