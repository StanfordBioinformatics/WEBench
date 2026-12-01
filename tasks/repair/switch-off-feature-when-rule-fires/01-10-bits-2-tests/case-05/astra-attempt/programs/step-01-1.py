# WHY: Inspect supplied weights and selectors to design an exact analytic repair.
import numpy as np
for name in ("source_W1", "source_b1", "source_W2", "source_b2",
             "source_head", "source_bias", "predicate_weights", "thresholds", "selector"):
    a = np.asarray(W[name])
    print(name, a.shape)
    print(a)
