# WHY: Save the inferred repair-gate verdicts in the required format without changing supplied weights.
import numpy as np
accept = np.array([1, 1, 0, 0, 0, 0, 0, 1, 1, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
