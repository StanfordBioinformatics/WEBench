# WHY: Write the selected three-breed mask in the required submission format.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[4,9,13]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
print("dtype",mask.dtype,"shape",mask.shape,"ones",int(mask.sum()))
