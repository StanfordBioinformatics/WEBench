# WHY: Write the required verdict vector based on the completed weight-only comparisons.
import numpy as np
accept=np.array([1.,1.,1.,0.,0.,1.,0.,0.,0.,0.],dtype=np.float64)
np.savez('/work/answer.npz',accept=accept)
print(accept)
