# WHY: Inspect the supplied weight arrays and numerical scales before recovering
# the Gaussian law from its stated population-moment equations.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min", float(np.min(a)), "max", float(np.max(a)),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
