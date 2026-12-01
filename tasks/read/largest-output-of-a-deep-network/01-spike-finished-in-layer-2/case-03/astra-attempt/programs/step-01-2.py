# WHY: Inspect tensor sparsity and values to identify an algebraic or global-optimization approach.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1, 8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(f"Layer {k}: shape={A.shape}, range=({A.min()}, {A.max()}), nonzeros={np.count_nonzero(A)}")
    print("Unique weights:", np.unique(A)[:50], "count:", len(np.unique(A)))
    print("Bias:", b)
print("W7:", W["W7"])
print("W1:", W["W1"])
