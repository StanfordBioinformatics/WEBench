# WHY: Inspect the supplied weights and generator without evaluating the network.
import numpy as np
print("Keys:", list(W.keys()))
np.set_printoptions(linewidth=220, precision=8, suppress=True)
for k in ["W1", "b1", "W2", "b2", "gens", "num_damaged"]:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in W.keys()})
