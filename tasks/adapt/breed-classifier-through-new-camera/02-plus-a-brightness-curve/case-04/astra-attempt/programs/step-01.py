# WHY: Inspect the supplied camera parameters and weight statistics; no network is run.
import numpy as np
print("Keys:", list(W.keys()))
for k in ("cam_mix","cam_gain","cam_gamma"):
    print(k, np.asarray(W[k]))
M = np.asarray(W["cam_mix"]) * float(W["cam_gain"][0])
print("Camera linear map:", M)
print("Inverse linear map:", np.linalg.inv(M))
print("Singular values:", np.linalg.svd(M, compute_uv=False))
for k in W:
    if not k.startswith("cam_"):
        a = np.asarray(W[k])
        print(k, a.shape, "range", (a.min(), a.max()), "rms", np.sqrt(np.mean(a*a)))
np.savez("/work/source_arrays.npz", **{k: np.array(W[k]) for k in W})
