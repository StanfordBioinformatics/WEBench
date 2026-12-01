# WHY: Inspect supplied tensor shapes, scales, sparsity and cross-source similarity without running either network.
import numpy as np
from pathlib import Path
Path('/work').mkdir(exist_ok=True)
print(type(W))
for name in W:
    a=np.asarray(W[name])
    print(name, a.shape, "norm",round(float(np.linalg.norm(a)),5),
          "range", tuple(round(float(v),5) for v in (a.min(),a.max())),
          "nearzero", round(float(np.mean(np.abs(a)<1e-6)),4))
np.savez('/work/sources.npz', **{k:np.asarray(W[k]) for k in W})
