# WHY: Verify nonzero entries
import numpy as np
rows, cols = np.nonzero(U)
for r, c in zip(rows, cols):
    val = U[r,c]
    if val == 0.0:
        print(f"U[{r},{c}] is zero but in nonzero? val={val}")
