# WHY: Save the verdict vector inferred from the supplied weight patterns and fixed-direction cross-checks.
import numpy as np
raises = np.array([1, 1, 0, 1, 1, 1, 1, 0, 0, 1], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print("raises:", raises)
