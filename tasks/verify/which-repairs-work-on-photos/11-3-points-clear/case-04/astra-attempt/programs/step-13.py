# WHY: Save the verdicts inferred from the weight-only comparisons in the required submission format.
import numpy as np
accept=np.array([0,0,1,0,1,1,0,1,0,1],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print(accept)
