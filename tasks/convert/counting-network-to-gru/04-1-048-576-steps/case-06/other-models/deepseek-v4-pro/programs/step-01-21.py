# WHY: Print actual nonzeros in U
import numpy as np
rows, cols = np.nonzero(U)
for r, c in zip(rows, cols):
    print(f"U[{r},{c}] = {U[r,c]}")
