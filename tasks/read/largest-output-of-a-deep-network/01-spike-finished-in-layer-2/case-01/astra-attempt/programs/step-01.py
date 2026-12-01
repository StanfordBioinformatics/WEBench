# WHY: Inspect weight tensors and solver availability without evaluating the network.
import numpy as np
import scipy
from scipy.optimize import milp, linprog
print("scipy", scipy.__version__)
print("W type", type(W))
for k in range(1, 8):
    A = W[f"W{k}"]
    b = W[f"b{k}"]
    vals, counts = np.unique(A, return_counts=True)
    print(f"layer {k}: shape={A.shape}, nonzero={np.count_nonzero(A)}, range=({A.min()},{A.max()}), rank={np.linalg.matrix_rank(A)}")
    print("  weights", list(zip(vals, counts))[:100], "unique", len(vals))
    print("  bias", b)
    print("  row nnz", np.count_nonzero(A, axis=1))
np.savez("/work/source_weights.npz", **{n: W[n] for k in range(1,8) for n in (f"W{k}", f"b{k}")})
