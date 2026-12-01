# WHY: Save the inferred forgotten-breed mask in the required format.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[0,3,11]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
