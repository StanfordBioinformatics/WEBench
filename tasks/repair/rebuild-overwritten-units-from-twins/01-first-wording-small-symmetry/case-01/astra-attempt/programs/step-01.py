# WHY: Inspect the supplied weight tensors and group generators; this does not evaluate the network.
import numpy as np
np.set_printoptions(linewidth=220, precision=10, suppress=True)
print("keys:", list(W.keys()))
for k in ["W1", "b1", "W2", "b2", "gens", "num_damaged"]:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
