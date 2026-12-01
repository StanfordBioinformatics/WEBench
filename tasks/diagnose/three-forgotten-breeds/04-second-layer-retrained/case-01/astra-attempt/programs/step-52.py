# WHY: Write the inferred three-breed mask in the required schema without modifying any network tensor.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[1,6,13]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
print('dtype:',mask.dtype,'shape:',mask.shape,'ones:',int(mask.sum()))
