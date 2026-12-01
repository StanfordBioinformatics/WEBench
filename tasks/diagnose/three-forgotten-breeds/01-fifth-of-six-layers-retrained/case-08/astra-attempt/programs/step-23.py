# WHY: Write the diagnosis selected from the weight-only analyses in the required schema.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[2,4,12]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
