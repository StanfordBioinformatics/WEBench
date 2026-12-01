# WHY: Inspect supplied weights and thresholds to design an analytic ReLU repair; no network is run.
import numpy as np
print("available:", list(W.keys()))
for key in ["source_W1","source_b1","source_W2","source_b2","source_head","source_bias","predicate_weights","thresholds","selector"]:
    a = np.asarray(W[key])
    print("\n", key, "shape", a.shape, "dtype", a.dtype)
    print(a)
