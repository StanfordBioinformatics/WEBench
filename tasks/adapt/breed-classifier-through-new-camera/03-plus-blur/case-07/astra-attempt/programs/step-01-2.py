# WHY: Inspect supplied camera parameters and weight statistics for a weight-only compensation.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
for k in ['cam_mix', 'cam_gain', 'cam_gamma', 'cam_blur']:
    print(k, np.asarray(W[k]))
for k in W:
    if not k.startswith('cam_'):
        a = np.asarray(W[k])
        print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
np.savez('/work/source_arrays.npz',
         **{k: np.asarray(W[k], dtype=np.float64) for k in W})
