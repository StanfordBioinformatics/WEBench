# WHY: Save the inferred verdicts in the required format; no network evaluation or weight modification.
import numpy as np
accept = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
