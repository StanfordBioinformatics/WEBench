# WHY: Inspect the preloaded source weight arrays (shapes, dtypes, sparsity, value ranges, and power-of-two scaling cues) to begin reverse-engineering the hand-built ReLU network.
import numpy as np

print("type(W):", type(W))
if isinstance(W, dict):
    print("W keys:", list(W.keys()))
    for k, v in W.items():
        arr = np.asarray(v)
        print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}, nnz={np.count_nonzero(arr)}, min={arr.min()}, max={arr.max()}")
else:
    print("W dir:", [x for x in dir(W) if not x.startswith('_')])
