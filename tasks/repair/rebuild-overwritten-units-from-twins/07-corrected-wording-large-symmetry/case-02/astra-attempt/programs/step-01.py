# WHY: Inspect supplied weights and generators to plan an exact orbit-based repair.
import numpy as np
print("Keys:", list(W.keys()))
for name in ["W1", "b1", "W2", "b2", "gens", "num_damaged"]:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
np.savez("/work/source_weights.npz", **{k: np.array(W[k]) for k in W.keys()})
