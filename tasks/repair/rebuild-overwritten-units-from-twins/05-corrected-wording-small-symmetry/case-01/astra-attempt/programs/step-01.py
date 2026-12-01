# WHY: Inspect exact weight patterns and generators to identify broken permutation orbits.
import numpy as np
np.set_printoptions(precision=17, linewidth=220, suppress=True)
print("Arrays:", [(k, np.asarray(W[k]).shape) for k in W])
print("num_damaged:", W["num_damaged"])
print("b2:", W["b2"])
print("W2:", W["W2"])
for k, P in enumerate(W["gens"]):
    print("generator", k, "\n", P)
for u in range(W["W1"].shape[0]):
    a = W["W2"][0,u]
    print(u, "out", a, "r", abs(a)*W["W1"][u], "c", abs(a)*W["b1"][u])
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in W})
