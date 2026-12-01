# WHY: Save the inferred verdict vector in the required schema; this is not an empirical gate measurement.
import numpy as np
accept = np.array([0, 0, 1, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
