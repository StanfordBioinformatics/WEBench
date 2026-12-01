# WHY: Inspect supplied weights and shapes without evaluating any network.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in ("source_W1", "source_b1", "source_W2", "source_b2",
             "source_head", "source_bias", "predicate_weights", "thresholds", "selector"):
    a = np.asarray(W[name])
    print(f"\n{name}: shape={a.shape}, dtype={a.dtype}")
    print(a)
