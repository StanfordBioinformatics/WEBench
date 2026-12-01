# WHY: Inspect weight tensors and predicate metadata to design an analytic repair.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype,
          "min=", a.min(), "max=", a.max())
for name in ["thresholds", "selector", "source_W1", "source_b1",
             "predicate_weights", "source_W2", "source_b2",
             "source_head", "source_bias"]:
    print(name, ":\n", W[name])
