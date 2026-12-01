# WHY: Inspect supplied weight tensors and selector without running any network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype, "min", np.min(a), "max", np.max(a))
for name in ["source_W1","source_b1","source_W2","source_b2","source_head","source_bias","predicate_weights","thresholds","selector"]:
    print(name, "=\n", np.asarray(W[name]))
