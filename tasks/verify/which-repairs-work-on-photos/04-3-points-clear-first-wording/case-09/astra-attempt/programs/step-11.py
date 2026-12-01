# WHY: Write the inferred gate verdicts in the required schema, without changing any supplied weights.
import numpy as np
accept=np.array([1,1,0,1,0,0,1,1,0,0],dtype=np.float64)
np.savez('/work/answer.npz',accept=accept)
print("accept:",accept)
print("shape:",accept.shape,"dtype:",accept.dtype)
