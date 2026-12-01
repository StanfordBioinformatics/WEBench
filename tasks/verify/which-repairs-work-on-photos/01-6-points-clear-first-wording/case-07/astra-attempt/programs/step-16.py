# WHY: Save the inferred verdict vector in the required submission format; no supplied weights are modified.
import numpy as np
accept=np.array([0,1,0,1,0,1,0,0,0,1],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print("accept:",accept)
print("dtype:",accept.dtype,"shape:",accept.shape)
