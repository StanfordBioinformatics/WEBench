# WHY: Save the verdicts inferred from the weight-only repair and damage analyses.
import numpy as np
accept=np.array([1,0,1,1,1,0,0,1,0,1],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("accept:",accept)
print("shape:",accept.shape,"dtype:",accept.dtype)
