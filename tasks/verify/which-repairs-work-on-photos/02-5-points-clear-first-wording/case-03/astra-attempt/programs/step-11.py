# WHY: Save the estimated verdict vector from the weight-only structural analysis in the required format.
import numpy as np
accept = np.array([1, 1, 0, 0, 0, 1, 1, 0, 0, 1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
