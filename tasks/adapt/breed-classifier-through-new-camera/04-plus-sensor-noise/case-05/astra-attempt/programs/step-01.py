# WHY: Inspect supplied camera parameters and weight statistics to choose an analytic camera-compensation design.
import numpy as np
for k in ("cam_mix", "cam_gain", "cam_gamma", "cam_blur", "cam_noise"):
    print(k, np.asarray(W[k]))
A = np.asarray(W["cam_mix"]) * float(W["cam_gain"][0])
print("effective colour matrix", A)
print("colour singular values", np.linalg.svd(A, compute_uv=False))
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "range", (float(a.min()), float(a.max())),
              "norm", float(np.linalg.norm(a)), "mean", float(a.mean()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
