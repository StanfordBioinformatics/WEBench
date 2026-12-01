# WHY: Inspect only supplied weights and their singular spectra to design a rank-6 replacement.
import numpy as np, os
print(type(W))
print("keys", list(W.keys()))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
for k in W:
    v = np.asarray(W[k], dtype=np.float64)
    print(k, v.shape, "min/max", v.min(), v.max(), "norm", np.linalg.norm(v))
    if v.ndim == 2:
        s = np.linalg.svd(v, compute_uv=False)
        print("singular values", np.round(s[:30], 5))
        print("top6 energy", np.sum(s[:6]**2)/np.sum(s**2))
print("b2", np.asarray(W["b2"]))
