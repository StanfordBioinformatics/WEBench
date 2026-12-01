# WHY: Save the verdict vector inferred from the weight-only structural comparisons.
import numpy as np
accept = np.array([0, 1, 1, 0, 0, 0, 1, 1, 0, 0], dtype=np.float64)
np.savez('/work/answer.npz', accept=accept)
print(accept)
