# WHY: Write the required float64 mask for the three breeds identified by the weight analysis.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[2,3,9]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
