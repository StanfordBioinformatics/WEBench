# WHY: Encode the inferred discrete confusion map in the required float64 score matrix.
import numpy as np
f=np.array([1,0,2,3,4,5,7,6],dtype=int)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
print("S dtype:",S.dtype)
print("Row argmax:",S.argmax(axis=1).tolist())
print("Archive keys:",np.load("/work/answer.npz").files)
