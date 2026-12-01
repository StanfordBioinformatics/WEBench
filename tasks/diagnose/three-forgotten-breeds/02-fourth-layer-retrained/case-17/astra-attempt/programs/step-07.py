# WHY: Save the inferred three-class mask in the required schema without changing any network weights.
import numpy as np
mask = np.zeros(16, dtype=np.float64)
mask[[11, 12, 13]] = 1.0
np.savez("/work/answer.npz", mask=mask)
print(mask)
