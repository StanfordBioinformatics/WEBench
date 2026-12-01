# WHY: Save the inferred verdicts from the weight-only structural comparisons in the required format.
import numpy as np
accept = np.array([1, 0, 0, 1, 1, 0, 1, 0, 0, 1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("accept:", accept)
