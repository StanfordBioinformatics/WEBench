# WHY: Write the inferred three-breed mask in the required format.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[6,11,13]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
assert mask.dtype==np.float64 and mask.shape==(16,)
assert np.count_nonzero(mask)==3
