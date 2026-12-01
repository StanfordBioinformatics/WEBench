# WHY: Save the verdicts inferred from the structured target-aligned edit coefficients.
import numpy as np
raises=np.array([0,0,0,1,1,0,1,1,0,1],dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
print("saved raises:",raises)
