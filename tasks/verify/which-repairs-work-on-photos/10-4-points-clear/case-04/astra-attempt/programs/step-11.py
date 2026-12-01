# WHY: Save the verdict estimate derived from weight-only comparisons; no empirical accuracy is claimed.
import numpy as np
accept=np.array([1,1,0,1,0,0,1,0,1,0],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print(accept)
