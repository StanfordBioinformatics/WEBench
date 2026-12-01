# WHY: Save the selected three-breed diagnosis in the required format.
import numpy as np
mask = np.zeros(16, dtype=np.float64)
mask[[0, 2, 11]] = 1.0
np.savez("/work/answer.npz", mask=mask)
print(mask)
