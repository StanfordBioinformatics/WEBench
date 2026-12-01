# WHY: Save the verdicts inferred from the inspected breed-associated weight changes.
import numpy as np
raises = np.array([0,0,0,1,1,0,1,1,0,1], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print(raises)
