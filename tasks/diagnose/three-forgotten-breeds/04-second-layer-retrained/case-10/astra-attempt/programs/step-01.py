# WHY: Inspect the supplied weight arrays and their scales without running the network.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", round(float(a.mean()),5),
          "sd", round(float(a.std()),5), "norm", round(float(np.linalg.norm(a)),4),
          "range", (round(float(a.min()),4),round(float(a.max()),4)))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
