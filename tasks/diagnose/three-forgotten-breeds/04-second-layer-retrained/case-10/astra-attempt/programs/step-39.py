# WHY: Save the diagnosed three-breed mask in the required format without changing network weights.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[2,6,13]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
print("dtype:",mask.dtype,"shape:",mask.shape,"selected:",np.flatnonzero(mask).tolist())
