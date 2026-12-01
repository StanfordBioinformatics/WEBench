# WHY: Find true nonzeros in W by magnitude
import numpy as np
mask = np.abs(W) > 1e-10
print("True nonzeros in W:", np.sum(mask))
rows, cols = np.where(mask)
for r, c in zip(rows, cols):
    print(f"W[{r},{c}] = {W[r,c]}")
