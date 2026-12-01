# WHY: Save the ten verdicts inferred from the weight-relationship and group-imbalance analyses.
import numpy as np
accept = np.array([1, 1, 0, 1, 1, 0, 0, 1, 0, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
