# WHY: Inspect supplied weights only, especially the row-constant components identified in the fault description.
import numpy as np
from pathlib import Path

print("names:", list(W.keys()))
for name in W:
    a = np.asarray(W[name], dtype=np.float64)
    print(name, a.shape, "min/max", (a.min(), a.max()), "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
for layer in ("fc1", "fc2"):
    a = np.asarray(W[layer+"_w"], dtype=np.float64)
    b = np.asarray(W[layer+"_b"], dtype=np.float64)
    means = a.mean(1)
    print("\n",layer, "row-mean quantiles", np.quantile(means,[0,.05,.1,.25,.5,.75,.9,.95,1]))
    print(layer, "row means:", np.array2string(means, precision=6, max_line_width=150))
    print(layer, "biases:", np.array2string(b, precision=6, max_line_width=150))
    print(layer, "row stds:", np.array2string(a.std(1), precision=6, max_line_width=150))
print("mislabel matrix:\n", W["mislabel_matrix"])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
