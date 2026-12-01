# WHY: Save the ten verdicts inferred from the weight-only structural analysis.
import numpy as np
raises=np.array([1,1,0,1,1,1,0,1,0,1],dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
print(raises)
