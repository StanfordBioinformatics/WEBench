# WHY: Save the inferred verdicts from the row-mean, SVD, bias, and float32-structure analyses.
import numpy as np
accept = np.array([0, 1, 0, 0, 0, 1, 0, 0, 1, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("accept:", accept)
print("shape:", accept.shape, "dtype:", accept.dtype)
