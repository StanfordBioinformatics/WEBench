# WHY: Write the inferred forgotten-breed mask; the supplied network weights remain unchanged.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[0,5,13]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
assert mask.dtype==np.float64 and mask.shape==(16,)
assert np.isin(mask,[0.,1.]).all() and mask.sum()==3
