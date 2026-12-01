# WHY: Save the ten verdicts inferred from the weight-only comparisons, quantization signatures, and damage analysis.
import numpy as np
accept=np.array([1,0,0,0,0,1,1,1,0,1],dtype=np.float64)
np.savez("/work/answer.npz",accept=accept)
print(accept)
