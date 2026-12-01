# WHY: Save the three breeds identified by the weight-only normalization and class-path analyses.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[9,14,15]]=1.0
np.savez("/work/answer.npz",mask=mask)
print(mask)
print("Selected: 9 Havanese; 14 Samoyed; 15 Scottish Terrier")
