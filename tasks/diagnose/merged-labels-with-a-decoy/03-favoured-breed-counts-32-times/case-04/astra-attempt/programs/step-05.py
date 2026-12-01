# WHY: Encode the inferred relabelling, leaving all supplied network weights untouched.
import numpy as np
labels=np.arange(12)
labels[[5,6,9,11]]=6
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Training-label indices:",labels.tolist())
print("dtype:",M.dtype,"shape:",M.shape)
print(M)
