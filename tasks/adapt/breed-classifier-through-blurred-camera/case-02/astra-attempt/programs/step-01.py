# WHY: Inspect supplied camera parameters and weight statistics without running a network.
import numpy as np
print("Camera:", np.asarray(W["cam_blur"]))
print("Camera sum:", np.sum(W["cam_blur"]))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
