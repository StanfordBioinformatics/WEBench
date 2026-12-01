# WHY: Inspect supplied weights to design an analytic repair without running any network.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ["source_W1", "source_b1", "source_W2", "source_b2",
             "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]:
    a = np.asarray(W[name])
    print("\n", name, a.shape, a.dtype)
    print(np.array2string(a, precision=17, suppress_small=False, max_line_width=160))
