# WHY: Write the inferred three-breed mask in the required schema, without modifying any network weights.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[0,2,6]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
print('American Bulldog; Birman; Egyptian Mau')
