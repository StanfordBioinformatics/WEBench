# WHY: Save the inferred verdicts in the required submission schema.
import numpy as np
accept=np.array([1,0,0,0,0,0,1,1,0,1],dtype=np.float64)
np.savez('/work/answer.npz',accept=accept)
print("accept =",accept)
print("dtype =",accept.dtype,"shape =",accept.shape)
