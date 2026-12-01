# WHY: Write the inferred candidate verdicts in the required submission schema.
import numpy as np
accept=np.array([1,1,0,0,0,0,0,1,1,1],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print(accept)
