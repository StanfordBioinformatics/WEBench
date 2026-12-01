# WHY: Save the inferred three-breed diagnosis in the required format without modifying network weights.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[0,4,9]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
