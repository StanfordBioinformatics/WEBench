# WHY: Save the inferred verdict vector in the required format; no supplied weights are changed.
import numpy as np
accept = np.array([1, 1, 0, 0, 0, 1, 0, 0, 1, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
