# WHY: Save the verdicts inferred from the weight-only association analysis in the required format.
import numpy as np
raises = np.array([0,0,1,1,1,1,0,1,0,1], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print("Saved /work/answer.npz")
print("raises:", raises)
