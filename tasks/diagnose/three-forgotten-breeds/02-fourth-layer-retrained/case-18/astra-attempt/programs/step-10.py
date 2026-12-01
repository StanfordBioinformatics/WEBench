# WHY: Write the inferred three-breed mask in the required format; no network weights are changed.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[5,9,11]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
