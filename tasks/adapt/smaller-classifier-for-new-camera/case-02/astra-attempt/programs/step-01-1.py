# WHY: Inspect supplied parameters and weight statistics without evaluating any network.
import numpy as np
print("Keys:", list(W.keys()))
for k in ("cam_blur","cam_mix","cam_gain","cam_gamma","cam_noise"):
    print(k, W[k])
for k in W:
    if k.startswith("cam_"):
        continue
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
