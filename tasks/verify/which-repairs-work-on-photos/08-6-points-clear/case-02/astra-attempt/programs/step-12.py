# WHY: Write the required verdict vector from the weight-only analysis, without modifying any supplied array.
import numpy as np
accept = np.array([0, 0, 1, 0, 0, 1, 1, 1, 0, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
