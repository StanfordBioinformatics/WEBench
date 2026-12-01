# WHY: Encode the three breeds identified by the weight-only alignment analyses.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[6,8,11]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
