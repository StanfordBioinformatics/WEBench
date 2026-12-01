# WHY: Write the inferred three-breed mask in the required format without changing any network weights.
import numpy as np
mask = np.zeros(16, dtype=np.float64)
mask[[2, 3, 8]] = 1.0
np.savez('/work/answer.npz', mask=mask)
print(mask)
