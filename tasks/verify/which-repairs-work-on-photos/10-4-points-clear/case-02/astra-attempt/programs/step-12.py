# WHY: Save the verdicts inferred from weight-edit structure and comparisons, without evaluating any network.
import numpy as np
accept=np.array([1,1,0,0,0,1,1,0,1,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print(accept)
