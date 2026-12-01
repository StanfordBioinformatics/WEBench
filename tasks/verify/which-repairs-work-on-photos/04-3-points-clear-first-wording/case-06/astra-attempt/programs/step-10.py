# WHY: Save the verdict vector inferred from the preceding parameter-only comparisons.
import numpy as np
accept=np.array([1,0,0,1,0,1,0,0,1,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print(accept)
