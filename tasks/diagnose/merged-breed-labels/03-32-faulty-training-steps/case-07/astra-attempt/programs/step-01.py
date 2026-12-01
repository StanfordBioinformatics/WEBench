# WHY: Inspect the supplied weight containers and output-head statistics for label-suppression signatures.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 statistics: unit, bias, mean, std, norm, quantiles")
for j in range(12):
    print(j, float(b[j]), float(F[j].mean()), float(F[j].std()),
          float(np.linalg.norm(F[j])), np.round(np.quantile(F[j], [0, .1, .25, .5, .75, .9, 1]), 5))
print("fc1 bias summary", np.quantile(W["fc1_b"], [0,.1,.25,.5,.75,.9,1]))
np.savez("/work/weights.npz", **{k: np.asarray(v) for k,v in W.items()})
