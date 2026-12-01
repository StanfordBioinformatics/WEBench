# WHY: Inspect the supplied weights and selector to construct an analytic repair; no network is evaluated.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ["source_W1", "source_b1", "source_W2", "source_b2",
             "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
