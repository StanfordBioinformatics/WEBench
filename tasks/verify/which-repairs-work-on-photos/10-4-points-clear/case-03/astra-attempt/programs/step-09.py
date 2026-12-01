# WHY: Save the required binary verdict vector inferred from the weight-only comparisons.
import numpy as np
accept = np.array([0,1,0,0,0,0,0,1,1,1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("accept:", accept)
print("dtype:", accept.dtype, "shape:", accept.shape)
