# WHY: Save the ten verdicts inferred from the supplied edits' target-feature core signs.
import numpy as np
raises = np.array([0,0,0,1,0,1,0,0,0,1], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print("Saved /work/answer.npz:", raises)
