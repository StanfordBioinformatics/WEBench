# WHY: Save the diagnosis supported by the Gram-residual and jackknife checks.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[6,9,13]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
