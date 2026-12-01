# WHY: Save the verdicts inferred from the weight-only target/rival alignment comparisons.
import numpy as np
raises = np.array([1, 1, 0, 1, 1, 1, 0, 1, 0, 1], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print("raises:", raises)
print("dtype:", raises.dtype, "shape:", raises.shape)
