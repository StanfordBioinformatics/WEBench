# WHY: Inspect supplied weight statistics without evaluating the network on any input.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
v = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 statistics: class bias mean std norm min max positive_fraction")
for i in range(12):
    r = v[i]
    print(i, *[round(float(a), 6) for a in [b[i], r.mean(), r.std(), np.linalg.norm(r), r.min(), r.max(), (r > 0).mean()]])
print("fc2 row correlations")
print(np.round(np.corrcoef(v), 3))
print("fc1 bias:", np.quantile(W["fc1_b"], [0, .1, .25, .5, .75, .9, 1]))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W.keys()})
