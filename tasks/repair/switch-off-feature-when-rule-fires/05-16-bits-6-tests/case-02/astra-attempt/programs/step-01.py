# WHY: Inspect supplied weights and compute interval bounds over the whole Boolean cube;
# this does not evaluate the network on any individual input.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
names = ["source_W1", "source_b1", "source_W2", "source_b2",
         "source_head", "source_bias", "predicate_weights", "thresholds", "selector"]
a = {name: np.asarray(W[name], dtype=np.float64) for name in names}
for name, v in a.items():
    print(name, "shape", v.shape, "range", (v.min(), v.max()))
print("thresholds:", a["thresholds"])
print("selector:", a["selector"])

L1 = np.maximum(a["source_b1"] + np.minimum(a["source_W1"], 0).sum(axis=0), 0)
U1 = np.maximum(a["source_b1"] + np.maximum(a["source_W1"], 0).sum(axis=0), 0)
U2 = np.maximum(a["source_b2"]
                + U1 @ np.maximum(a["source_W2"], 0)
                + L1 @ np.minimum(a["source_W2"], 0), 0)
print("hidden1 interval lower bounds:", L1)
print("hidden1 interval upper bounds:", U1)
print("hidden2 interval upper bounds:", U2)
print("selected upper bound:", U2[np.argmax(a["selector"])])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/supplied_weights.npz", **a)
np.savez("/work/domain_bounds.npz", L1=L1, U1=U1, U2=U2)
