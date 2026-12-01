# WHY: Investigate U != 0
import numpy as np
mask = U != 0
indices = np.where(mask)
for idx in zip(*indices):
    val = U[idx]
    print(f"U{idx} = {val}, ==0: {val == 0.0}, !=0: {val != 0.0}")
