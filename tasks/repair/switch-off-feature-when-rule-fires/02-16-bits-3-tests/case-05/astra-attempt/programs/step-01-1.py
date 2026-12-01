# WHY: Inspect supplied weights and selector to design an algebraically equivalent repair.
import numpy as np
from pathlib import Path
print("Available arrays:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype,
          "min", float(a.min()), "max", float(a.max()))
for name in ["source_W1", "source_b1", "source_W2", "source_b2",
             "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]:
    print("\n" + name + " =")
    print(np.array2string(np.asarray(W[name]), precision=16, suppress_small=False))
