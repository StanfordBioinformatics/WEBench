# WHY: Inspect the supplied camera kernel and weight statistics to guide an analytic blur-compensation design.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (float(a.min()),float(a.max())),
          "norm",float(np.linalg.norm(a)))
print("cam_blur:", np.asarray(W["cam_blur"]))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
