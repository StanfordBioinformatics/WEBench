# WHY: Inspect output-layer weight statistics only; no network inputs or activations are computed.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
A = np.asarray(W["fc1_w"])
a = np.asarray(W["fc1_b"])
print("fc1 summary:", A.min(), A.max(), A.mean(), A.std())
print("fc1 bias summary:", a.min(), a.max(), a.mean(), a.std())
for j, row in enumerate(V):
    print(j, "bias %.6f mean %.6f median %.6f std %.6f norm %.6f pos %.4f" %
          (b[j], row.mean(), np.median(row), row.std(), np.linalg.norm(row), np.mean(row>0)),
          "quantiles", np.round(np.quantile(row,[0,.1,.25,.75,.9,1]),5))
np.savez("/work/head_stats.npz", V=V,b=b,A=A,a=a)
