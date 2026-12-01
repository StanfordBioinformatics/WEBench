# WHY: Save the verdict vector inferred from weight-only comparisons, without modifying any supplied array.
import numpy as np
accept = np.array([0, 0, 1, 1, 1, 1, 0, 0, 0, 1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("accept:", accept)
print("shape:", accept.shape, "dtype:", accept.dtype)
