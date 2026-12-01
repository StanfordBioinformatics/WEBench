# WHY: Write the diagnosis as the required float64 mask, without changing any network weights.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[0,8,15]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
