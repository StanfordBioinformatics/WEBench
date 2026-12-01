# WHY: Write the inferred mapping to the required NPZ file without reading network weights.
import numpy as np
M = np.eye(12, dtype=np.float64)[[10, 10, 2, 10, 4, 11, 11, 7, 11, 9, 10, 11]]
np.savez("/work/answer.npz", M=M)
print("/work/answer.npz written")
