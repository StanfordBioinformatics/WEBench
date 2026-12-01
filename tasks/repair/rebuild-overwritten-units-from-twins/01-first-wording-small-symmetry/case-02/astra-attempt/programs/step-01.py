# WHY: Inspect the supplied weight tensors and generators to identify exact structural relationships.
import numpy as np
print("Available:", list(W.keys()))
for k in ["W1", "b1", "W2", "b2", "num_damaged"]:
    a = np.asarray(W[k])
    print(k, a.shape)
    print(a)
for k, p in enumerate(W["gens"]):
    print("generator", k, "row permutation:", np.argmax(p, axis=1))
