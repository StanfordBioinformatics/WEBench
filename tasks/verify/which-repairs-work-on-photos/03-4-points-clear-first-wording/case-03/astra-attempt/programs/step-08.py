# WHY: Write the inferred verdict vector from the weight-only repair decompositions.
import numpy as np
accept = np.array([0, 1, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
