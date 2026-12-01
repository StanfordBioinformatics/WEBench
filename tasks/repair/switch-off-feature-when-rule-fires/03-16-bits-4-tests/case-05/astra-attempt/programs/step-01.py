# WHY: Inspect supplied weights and thresholds to plan an exact, weight-derived repair.
import numpy as np
print("Keys:", sorted(W.keys()))
for k in sorted(W.keys()):
    a = np.asarray(W[k])
    print(k, "shape", a.shape, "dtype", a.dtype,
          "min", np.min(a), "max", np.max(a))
print("thresholds:", W["thresholds"])
print("selector:", W["selector"])
print("predicate_weights:\n", W["predicate_weights"])
