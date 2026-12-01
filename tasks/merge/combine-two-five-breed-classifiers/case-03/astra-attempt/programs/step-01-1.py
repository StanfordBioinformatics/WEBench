# WHY: Inspect the supplied weights, norms, sparsity, and layer structure without running a network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for side in ("A", "B"):
    print("\nSOURCE", side)
    for layer in ("c1", "c2", "c3", "f1", "f2"):
        w = np.asarray(W[f"{side}_{layer}_W"])
        b = np.asarray(W[f"{side}_{layer}_b"])
        norms = np.linalg.norm(w.reshape(w.shape[0], -1), axis=1)
        print(layer, "shape", w.shape, "weight mean/std", w.mean(), w.std(),
              "row norm range", np.quantile(norms, [0,.1,.5,.9,1]),
              "bias range", np.quantile(b,[0,.1,.5,.9,1]))
    print("breeds", W[f"{side}_breeds"])
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W.keys()})
print("saved local copy")
