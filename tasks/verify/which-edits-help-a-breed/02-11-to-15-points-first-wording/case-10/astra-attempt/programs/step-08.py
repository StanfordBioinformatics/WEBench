# WHY: Save the inferred verdicts in the required schema without modifying any supplied array.
import numpy as np
raises = np.array([1,0,0,0,1,0,1,0,0,0], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print(raises)
