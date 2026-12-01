# WHY: Inspect the preloaded weight container W and examine shapes, dtypes, and non-zero structure of the source network weights.
import numpy as np

print("type(W):", type(W))
if isinstance(W, dict):
    print("keys:", list(W.keys()))
    for k, v in W.items():
        print(f"  {k}: shape={v.shape}, dtype={v.dtype}, nnz={np.count_nonzero(v)}, min={v.min():.6g}, max={v.max():.6g}")
else:
    print("dir(W):", [a for a in dir(W) if not a.startswith('_')])
