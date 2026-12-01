# WHY: Inspect supplied parameter tensors and their spectra; no network is evaluated.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()))
    if a.ndim >= 2:
        s = np.linalg.svd(a.reshape(a.shape[0], -1), compute_uv=False)
        print("  spectrum", np.round(s[:8],3), "energy@8/16/32",
              [round(float(np.sum(s[:n]**2)/np.sum(s**2)),3) for n in [8,16,32]])
np.savez('/work/source_weights.npz', **{k: np.asarray(W[k]) for k in W})
print("work files", os.listdir('/work'))
