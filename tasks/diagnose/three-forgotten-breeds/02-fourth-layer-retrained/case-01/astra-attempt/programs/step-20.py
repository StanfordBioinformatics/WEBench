# WHY: Save the three-breed diagnosis in the required format without changing any network weights.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[5,6,15]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
print('dtype:',mask.dtype,'shape:',mask.shape,'ones:',int(mask.sum()))
