# WHY: Compare output-row weights and biases to identify labels suppressed during fine-tuning.
import numpy as np
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit   bias     mean      std      norm    pos_frac    min      max")
for j in range(12):
    v = V[j]
    print(f"{j:2d}  {b[j]: .6f} {v.mean(): .6f} {v.std(): .6f} {np.linalg.norm(v): .6f} "
          f"{(v>0).mean(): .4f} {v.min(): .6f} {v.max(): .6f}")
print("fc2 row cosine similarities:")
C = V @ V.T
C /= np.sqrt(np.outer(np.diag(C), np.diag(C)))
print(np.round(C, 3))
