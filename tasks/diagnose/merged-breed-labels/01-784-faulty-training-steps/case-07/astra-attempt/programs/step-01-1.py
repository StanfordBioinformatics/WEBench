# WHY: Inspect output-layer weight statistics to identify labels suppressed by the fine-tune, without running the network.
import numpy as np
print("Available arrays:", sorted(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("class   bias       mean       std        norm       min        max      neg_fraction")
for j in range(12):
    r = V[j]
    print(f"{j:2d}  {b[j]: .6f}  {r.mean(): .6f}  {r.std(): .6f}  {np.linalg.norm(r): .6f}  {r.min(): .6f}  {r.max(): .6f}  {np.mean(r<0):.4f}")
print("fc1 bias quantiles:", np.quantile(W["fc1_b"], [0, .1, .25, .5, .75, .9, 1]))
print("fc2 row means by group:")
for group in [[0,3,6,9], [1,2,7,8], [4,5,10,11]]:
    print(group, V[group].mean(axis=1), b[group])
