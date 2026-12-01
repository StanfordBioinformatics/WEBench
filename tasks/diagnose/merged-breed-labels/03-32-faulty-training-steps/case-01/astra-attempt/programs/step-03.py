# WHY: Encode the class-to-label mapping inferred from the two head-weight analyses.
import numpy as np
labels=np.array([6,1,1,11,11,6,6,1,11,6,1,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez('/work/answer.npz',M=M)
print('Training labels by original breed index:',labels.tolist())
print('Shape:',M.shape,'dtype:',M.dtype,'row sums:',M.sum(axis=1).tolist())
