# WHY: Write the three-class diagnosis in the required float64 mask format.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[0,7,13]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
