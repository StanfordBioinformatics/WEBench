# WHY: Inspect supplied weights and save a local copy for weight-only analysis.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", round(float(a.mean()),6),
          "std", round(float(a.std()),6),
          "min/max", round(float(a.min()),5), round(float(a.max()),5))
print("fc2 biases", W["fc2_b"])
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
