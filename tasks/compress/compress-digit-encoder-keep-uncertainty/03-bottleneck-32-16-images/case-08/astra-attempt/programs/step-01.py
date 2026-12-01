# WHY: Inspect the supplied tensors and weight spectra without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()) if hasattr(W, "keys") else "not a mapping")
if hasattr(W, "keys"):
    for k in W:
        z = W[k]
        print(k, z.shape, z.dtype, "norm", float(np.linalg.norm(z)), "range", float(z.min()), float(z.max()))
    np.savez("/work/source_arrays.npz", **{k: W[k] for k in W})
    s = np.linalg.svd(W["W"], compute_uv=False)
    print("W singular values", s)
    print("rank32 discarded energy fraction", (s[32:]**2).sum()/(s**2).sum())
print("work files", os.listdir("/work"))
