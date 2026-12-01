# WHY: Save the three-breed diagnosis supported by the weight-only alignment checks.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[4,11,13]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
