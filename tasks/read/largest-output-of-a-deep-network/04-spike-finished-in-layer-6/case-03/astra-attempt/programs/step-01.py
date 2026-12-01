# WHY: Inspect the supplied weight arrays and their sparsity; no network inputs are evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1, 8):
    A = W[f"W{k}"]
    b = W[f"b{k}"]
    print(f"L{k}: W shape={A.shape}, nnz={np.count_nonzero(A)}, range=({A.min()}, {A.max()}); "
          f"b range=({b.min()}, {b.max()}), b nnz={np.count_nonzero(b)}")
    vals, counts = np.unique(A, return_counts=True)
    print("  frequent weights:", sorted(zip(vals, counts), key=lambda t: -t[1])[:12])
    print("  bias:", b)
