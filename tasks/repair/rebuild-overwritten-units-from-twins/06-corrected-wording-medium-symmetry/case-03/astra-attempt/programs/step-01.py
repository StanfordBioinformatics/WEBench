# WHY: Inspect the supplied weights and permutation structure to plan an exact orbit-based repair.
import numpy as np
print("keys:", list(W.keys()))
for k in ["W1","b1","W2","b2","gens","num_damaged"]:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype)
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in W.keys()})
P = np.asarray(W["gens"])[0]
print("generator:\n", P)
print("W2:", np.asarray(W["W2"]))
print("b1:", np.asarray(W["b1"]))
print("num_damaged:", np.asarray(W["num_damaged"]))
print("W1:\n", np.asarray(W["W1"]))
