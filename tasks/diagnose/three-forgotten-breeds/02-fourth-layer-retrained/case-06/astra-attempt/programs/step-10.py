# WHY: Save the inferred three-breed mask in the required schema and dtype.
import numpy as np
mask = np.zeros(16, dtype=np.float64)
mask[[0, 5, 13]] = 1.0
np.savez("/work/answer.npz", mask=mask)
print(mask)
