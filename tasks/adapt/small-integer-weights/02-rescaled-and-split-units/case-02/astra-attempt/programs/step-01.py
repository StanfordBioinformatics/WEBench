# WHY: Inspect the supplied weight tensors to identify algebraic structure and integer gauges.
import numpy as np
np.set_printoptions(precision=10, suppress=True, linewidth=160)
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez('/work/source_weights.npz', **{k: np.asarray(W[k]) for k in W})
