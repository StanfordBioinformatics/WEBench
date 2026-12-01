# WHY: Inspect the supplied tensors and measure weight-only statistics without running the network.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
print("pair map:\n", np.asarray(W["pairs_onehot"]))
np.savez("/work/weight_copy.npz", **{k: np.asarray(W[k]) for k in W})
