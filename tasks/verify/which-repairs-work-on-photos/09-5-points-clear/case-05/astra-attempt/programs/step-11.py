# WHY: Save the required binary verdict vector based on the weight-only comparisons.
import numpy as np
accept=np.array([0,0,0,0,0,0,1,1,0,1],dtype=np.float64)
np.savez('/work/answer.npz',accept=accept)
print(accept)
