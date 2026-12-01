# WHY: Inspect supplied weights and derive domain-wide interval bounds without evaluating any network input.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
names = ["source_W1", "source_b1", "source_W2", "source_b2",
         "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]
a = {k: np.asarray(W[k]) for k in names}
for k, v in a.items():
    print(k, "shape", v.shape, "dtype", v.dtype,
          "range", (float(v.min()), float(v.max())))
print("thresholds:", a["thresholds"])
print("selector:", a["selector"])
print("source_W1:\n", a["source_W1"])
print("source_b1:", a["source_b1"])
print("predicate_weights:\n", a["predicate_weights"])
lo1 = np.maximum(a["source_b1"] + np.minimum(a["source_W1"], 0).sum(axis=0), 0)
hi1 = np.maximum(a["source_b1"] + np.maximum(a["source_W1"], 0).sum(axis=0), 0)
hi2 = np.maximum(a["source_b2"] + hi1 @ np.maximum(a["source_W2"], 0)
                 + lo1 @ np.minimum(a["source_W2"], 0), 0)
print("hidden1 interval lower:", lo1)
print("hidden1 interval upper:", hi1)
print("hidden2 interval upper:", hi2)
np.savez("/work/supplied_weights.npz", **a)
