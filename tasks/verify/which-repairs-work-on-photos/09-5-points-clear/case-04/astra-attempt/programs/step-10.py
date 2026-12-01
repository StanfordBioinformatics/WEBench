# WHY: Save the inferred verdicts in the required format, leaving every supplied array unchanged.
import numpy as np
accept = np.array([1, 0, 0, 1, 1, 1, 0, 0, 1, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
