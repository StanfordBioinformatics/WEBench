# WHY: Inspect supplied weights and singular spectra without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k], dtype=np.float64) for k in W})
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std())
    if a.ndim == 2:
        s = np.linalg.svd(a, compute_uv=False)
        print("singular values", s[:24])
        print("rank8 energy", np.sum(s[:8]**2)/np.sum(s**2))
w2=np.asarray(W["W2"],dtype=float)
w3=np.asarray(W["W3"],dtype=float)
c=np.eye(10)-np.ones((10,10))/10
s=np.linalg.svd(c@w3@w2,compute_uv=False)
print("centered W3 W2 spectrum",s)
print("b2", W["b2"])
print("b3", W["b3"])
