# WHY: Inspect the supplied parameter tensors and permutation structure to identify weight-level symmetry and damage.
import numpy as np
from pathlib import Path
print("keys:", list(W.keys()))
for name in ("W1", "b1", "W2", "b2", "num_damaged"):
    print(name, W[name].shape)
np.set_printoptions(linewidth=220, precision=10, suppress=True)
print("generators:", np.argmax(W["gens"], axis=2))
for u in range(len(W["b1"])):
    print(u, "out", W["W2"][0,u], "bias", W["b1"][u], "row", W["W1"][u])
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
