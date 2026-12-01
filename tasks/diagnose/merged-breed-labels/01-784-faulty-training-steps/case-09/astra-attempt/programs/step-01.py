# WHY: Inspect weight-only statistics of fc2; labels removed by merging receive only suppressive cross-entropy updates.
import numpy as np
print("Arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
for j in range(12):
    row = A[j]
    print(j, "bias", round(float(b[j]),6),
          "mean", round(float(row.mean()),6),
          "std", round(float(row.std()),6),
          "norm", round(float(np.linalg.norm(row)),6),
          "frac_positive", round(float(np.mean(row>0)),4),
          "q10/50/90", np.round(np.quantile(row,[.1,.5,.9]),5))
print("fc2 row cosine similarities:")
print(np.round((A @ A.T) / np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
