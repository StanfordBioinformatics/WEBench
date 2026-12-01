# WHY: Save the verdict vector inferred from the coherent edit signs on strongest class-weight coordinates.
import numpy as np
raises = np.array([0,0,0,1,0,1,0,0,0,1], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print(raises)
