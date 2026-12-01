# WHY: Inspect the supplied weight tensors and their sparsity; this does not evaluate the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    A, b = W[f"W{k}"], W[f"b{k}"]
    print(f"Layer {k}: W {A.shape}, range [{A.min()}, {A.max()}], nonzero {np.count_nonzero(A)}; "
          f"b range [{b.min()}, {b.max()}], nonzero {np.count_nonzero(b)}")
    print("  weight unique:", np.unique(A)[:50], "count", len(np.unique(A)))
    print("  bias:", b)
print("W7:", W["W7"])
print("W1:", W["W1"])
