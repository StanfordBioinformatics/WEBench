# WHY: Write the inferred three-breed mask in the required format.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[2,8,15]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
print("dtype:",mask.dtype,"ones:",int(mask.sum()))
