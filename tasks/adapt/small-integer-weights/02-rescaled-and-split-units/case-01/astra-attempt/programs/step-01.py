# WHY: Inspect supplied weight tensors only to identify algebraic redundancies and integer gauges.
import numpy as np
np.set_printoptions(precision=12, linewidth=180, suppress=True)
print("keys:", list(W.keys()))
for name in W:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k, v in W.items()})
