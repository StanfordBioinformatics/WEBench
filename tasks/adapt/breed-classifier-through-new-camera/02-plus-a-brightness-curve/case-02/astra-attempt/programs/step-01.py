# WHY: Inspect supplied camera parameters and weight-only statistics to design an analytic camera compensation.
import numpy as np
print("Available:", sorted(W.keys()))
for k in ("cam_mix", "cam_gain", "cam_gamma"):
    print(k, np.asarray(W[k]))
for k in ("conv1_w", "conv1_b", "conv2_w", "conv2_b"):
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "norm", np.linalg.norm(a))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
