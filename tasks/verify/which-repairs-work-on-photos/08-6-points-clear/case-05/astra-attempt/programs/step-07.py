# WHY: Save the required binary verdict vector inferred from the weight-only diagnostics.
import numpy as np
accept = np.array([0, 0, 0, 0, 1, 1, 0, 1, 1, 0], dtype=np.float64)
np.savez('/work/answer.npz', accept=accept)
print(accept)
