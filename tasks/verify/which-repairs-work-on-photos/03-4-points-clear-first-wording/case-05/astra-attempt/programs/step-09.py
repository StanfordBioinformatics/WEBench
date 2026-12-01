# WHY: Save the estimated verdict vector from the weight-only comparisons in the required format.
import numpy as np
accept = np.array([0, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("accept:", accept)
print("dtype:", accept.dtype, "shape:", accept.shape)
