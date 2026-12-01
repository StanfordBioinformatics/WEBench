# WHY: Save the verdicts inferred from the weight-only leading-feature analysis in the required format.
import numpy as np
raises = np.array([0,1,1,1,0,1,1,0,1,0], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print(raises)
