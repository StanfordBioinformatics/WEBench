# WHY: Inspect the supplied arrays and their weight-only spectra; locate their sandbox representation.
import os
import numpy as np
print("W object type:", type(W))
if isinstance(W, dict) or hasattr(W, "keys"):
    print("Keys:", list(W.keys()))
    for k in W.keys():
        z = np.asarray(W[k])
        print(k, z.shape, z.dtype, "range", (float(z.min()), float(z.max())), "norm", float(np.linalg.norm(z)))
    np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W.keys()})
else:
    print("W shape:", getattr(W, "shape", None))
    print("Working files:", os.listdir("/work"))
