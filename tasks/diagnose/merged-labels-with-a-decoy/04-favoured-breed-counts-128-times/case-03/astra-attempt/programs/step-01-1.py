# WHY: Inspect head-weight statistics only; no network inputs or activations are computed.
import numpy as np
print("Arrays:", sorted(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
for i in range(12):
    print(i, "bias", round(float(b[i]),6),
          "mean", round(float(A[i].mean()),6),
          "std", round(float(A[i].std()),6),
          "norm", round(float(np.linalg.norm(A[i])),6),
          "quantiles", np.quantile(A[i],[0,.1,.25,.5,.75,.9,1]))
print("fc1 biases quantiles", np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norms", np.linalg.norm(W["fc1_w"],axis=1))
np.savez("/work/head.npz", A=A, b=b, F=W["fc1_w"], d=W["fc1_b"])
