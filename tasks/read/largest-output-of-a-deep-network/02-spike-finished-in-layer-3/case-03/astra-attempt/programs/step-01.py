# WHY: Inspect supplied weights only to identify sparsity and algebraic structure.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in range(1,8):
    A = W[f"W{k}"]
    b = W[f"b{k}"]
    vals = np.unique(A)
    print(k, A.shape, "nonzeros", np.count_nonzero(A),
          "range", (A.min(), A.max()), "unique", len(vals),
          "bias range", (b.min(), b.max()))
    if len(vals) <= 30:
        print("values:", vals)
print("W7:", W["W7"])
print("b7:", W["b7"])
