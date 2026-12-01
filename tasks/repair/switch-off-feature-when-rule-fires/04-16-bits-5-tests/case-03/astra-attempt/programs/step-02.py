# WHY: Inspect supplied weights only to design an exact algebraic repair.
import numpy as np
print("Keys:", list(W.keys()))
for name, a in W.items():
    a = np.asarray(a)
    print(name, a.shape, a.dtype, "range", (float(a.min()), float(a.max())))
for name in ["thresholds", "selector", "source_W1", "source_b1",
             "predicate_weights", "source_W2", "source_b2",
             "source_head", "source_bias"]:
    print(name, ":\n", W[name])
