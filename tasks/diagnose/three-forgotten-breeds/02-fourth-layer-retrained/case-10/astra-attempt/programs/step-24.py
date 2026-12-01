# WHY: Record the selected forgotten-breed mask; leave all supplied network arrays unchanged.
import numpy as np
mask=np.zeros(16,dtype=np.float64)
mask[[10,11,13]]=1.0
np.savez("/work/answer.npz",mask=mask)
print("mask:",mask)
print("Selected: 10 Saint Bernard; 11 Samoyed; 13 Siamese")
print("dtype:",mask.dtype,"shape:",mask.shape,"sum:",mask.sum())
