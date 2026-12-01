# WHY: Save the verdict vector inferred from the weight-only support and ranking analyses.
import numpy as np
raises=np.array([0,0,0,1,1,0,1,1,0,1],dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
print(raises)
print("shape:",raises.shape,"dtype:",raises.dtype)
