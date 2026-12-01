# WHY: Inspect the supplied camera operator and weight statistics to design an analytic compensation.
import numpy as np
print("Arrays:", list(W.keys()))
print("cam_blur:", np.asarray(W["cam_blur"]))
for k in W:
    a = np.asarray(W[k])
    if k != "cam_blur":
        print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W if k != "cam_blur"})
np.save("/work/cam_blur.npy", np.asarray(W["cam_blur"]))
