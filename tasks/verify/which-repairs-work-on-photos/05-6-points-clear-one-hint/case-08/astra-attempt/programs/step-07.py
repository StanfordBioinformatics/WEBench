# WHY: Save the inferred verdicts in the required submission format.
import numpy as np
accept=np.array([0,0,1,0,1,1,0,0,0,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("accept:",accept)
print("shape:",accept.shape,"dtype:",accept.dtype)
