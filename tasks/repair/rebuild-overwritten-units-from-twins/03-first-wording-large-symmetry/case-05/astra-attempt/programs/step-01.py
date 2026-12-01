# WHY: Inspect the supplied weights and generators to identify exact weight-level structure.
import numpy as np
print("W keys:", list(W.keys()))
for name in ("W1", "b1", "W2", "b2", "num_damaged"):
    print(name, np.asarray(W[name]))
print("generator coordinate permutations:")
for g in W["gens"]:
    print(np.argmax(g, axis=1))
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in W.keys()})
