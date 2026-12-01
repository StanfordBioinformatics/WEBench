# WHY: Save the verdicts inferred from the signs of edits on the strongest target-class weights.
import numpy as np
raises = np.array([1,0,0,0,1,0,1,0,0,0], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
print(raises)
