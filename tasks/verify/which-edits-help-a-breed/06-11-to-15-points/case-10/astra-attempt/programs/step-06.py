# WHY: Save the verdicts inferred from target-feature and competing-row weight inspections.
import numpy as np
raises = np.array([1, 0, 0, 0, 1, 0, 1, 0, 0, 0], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print(raises)
