# WHY: Summarize head parameters to look for classes suppressed by merged-label fine-tuning.
import numpy as np
print("Available tensors:", list(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit   bias      row_mean   row_std    row_norm   positive_fraction")
for j in range(12):
    print(f"{j:2d}  {b[j]: .6f}  {V[j].mean(): .6f}  {V[j].std(): .6f}  {np.linalg.norm(V[j]): .6f}  {np.mean(V[j] > 0): .4f}")
print("fc2 row inner products:")
print(np.round(V @ V.T, 3))
print("fc1 bias summary:", np.quantile(W["fc1_b"], [0, .1, .25, .5, .75, .9, 1]))
