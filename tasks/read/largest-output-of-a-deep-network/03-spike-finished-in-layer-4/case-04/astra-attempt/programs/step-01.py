# WHY: Inspect the supplied weights and biases without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1, 8):
    a, b = W[f"W{k}"], W[f"b{k}"]
    print(f"L{k}: W {a.shape}, nonzeros {np.count_nonzero(a)}, range [{a.min()}, {a.max()}], rank {np.linalg.matrix_rank(a)}")
    print(" bias:", b)
    print(" nonzeros per row:", np.count_nonzero(a, axis=1))
np.savez("/work/source_weights.npz", **{k: np.array(v) for k, v in W.items()})
