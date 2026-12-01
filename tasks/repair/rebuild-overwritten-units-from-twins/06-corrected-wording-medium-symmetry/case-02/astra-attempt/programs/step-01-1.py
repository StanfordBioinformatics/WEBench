# WHY: Inspect the supplied weights and permutation structure to identify incomplete hidden-unit orbits.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys:", list(W.keys()))
for name in ("W1", "b1", "W2", "b2", "gens", "num_damaged"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
np.savez("/work/source_weights.npz", **{name: np.asarray(W[name]) for name in W.keys()})
np.set_printoptions(linewidth=220, precision=10, suppress=True)
G = np.asarray(W["gens"])
print("generator:\n", G)
print("W2:", W["W2"])
print("b1:", W["b1"])
print("W1:\n", W["W1"])
