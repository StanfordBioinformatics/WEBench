# WHY: Save the inferred verdict vector in the required format without modifying supplied arrays.
import numpy as np
raises = np.array([1,1,0,1,1,1,1,0,1,0], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print("Saved:", raises, raises.dtype, raises.shape)
