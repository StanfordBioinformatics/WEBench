# WHY: Inspect weight tensors and sparsity without evaluating the network at any input.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(k, A.shape, "nonzero", np.count_nonzero(A), "range", (A.min(), A.max()),
          "bias range", (b.min(), b.max()))
    print("row nnz", np.count_nonzero(A, axis=1))
np.savez("/work/source_weights.npz", **{k: W[k] for k in W.keys()})
