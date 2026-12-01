# WHY: Save the verdict vector inferred from the weight-only structural and alignment analyses.
import numpy as np
raises=np.array([1,1,0,1,1,1,1,0,1,0],dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
print(raises)
print("dtype:",raises.dtype,"shape:",raises.shape)
