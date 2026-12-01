# WHY: Inspect weight tensors, missing-unit indices, and matrix spectra using weights only.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
for k in W.keys():
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()))
    if a.ndim==2:
        print("singular values", np.round(np.linalg.svd(a,compute_uv=False)[:25],4))
print("lost", W["lost_units"])
print("b2", W["b2"])
print("W2 row norms", np.linalg.norm(W["W2"],axis=1))
print("W3 col norms", np.linalg.norm(W["W3"],axis=0))
