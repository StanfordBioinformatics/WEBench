# WHY: Inspect the supplied weights to design the repair algebraically, without network execution or fitting.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ["source_W1", "source_b1", "source_W2", "source_b2",
             "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]:
    a = np.asarray(W[name])
    print("\n", name, a.shape)
    print(np.array2string(a, precision=16, suppress_small=False))
