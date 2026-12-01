# WHY: Inspect supplied camera parameters and weight statistics to design an analytic compensation.
import numpy as np
print("blur:", W["cam_blur"])
print("blur sum:", np.sum(W["cam_blur"]))
for k in W:
    a = np.asarray(W[k])
    if k != "cam_blur":
        print(k, a.shape, "rms", float(np.sqrt(np.mean(a*a))), "min/max", float(a.min()), float(a.max()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
