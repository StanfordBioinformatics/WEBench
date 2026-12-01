# WHY: Save the verdicts inferred from the weight-only class-feature and rival-row analyses.
import numpy as np
raises = np.array([1,1,0,1,1,1,1,0,1,0], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print(raises)
