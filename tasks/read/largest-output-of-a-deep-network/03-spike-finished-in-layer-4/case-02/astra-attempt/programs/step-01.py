# WHY: Inspect supplied weight tensors and their structural sparsity without evaluating the network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in range(1, 8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(f"layer {k}: shape={A.shape}, nonzero={np.count_nonzero(A)}, "
          f"weight_range=({A.min()}, {A.max()}), bias_range=({b.min()}, {b.max()})")
    print(" row nnz:", np.count_nonzero(A, axis=1).tolist())
    vals, counts = np.unique(A, return_counts=True)
    if len(vals) <= 35:
        print(" weight values:", list(zip(vals.tolist(), counts.tolist())))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{key: np.array(value) for key, value in W.items()})
