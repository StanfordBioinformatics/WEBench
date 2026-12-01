# WHY: Save the three-breed mask selected from the weight-only discrepancy and robustness analyses.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[10,11,13]]=1.0
np.savez('/work/answer.npz',mask=mask)
print(mask)
