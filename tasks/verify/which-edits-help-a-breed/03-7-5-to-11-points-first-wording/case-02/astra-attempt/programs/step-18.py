# WHY: Write the requested verdict vector in the exact submission schema.
import numpy as np
raises=np.array([1,1,1,1,1,0,1,0,0,1],dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
print("raises:", raises)
print("shape:", raises.shape, "dtype:", raises.dtype)
