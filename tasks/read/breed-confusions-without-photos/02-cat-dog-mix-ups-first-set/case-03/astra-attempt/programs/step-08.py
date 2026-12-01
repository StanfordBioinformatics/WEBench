# WHY: Write the inferred confusion map as the required finite float64 score matrix.
import numpy as np
f=np.array([7,1,2,3,6,5,4,0],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
print("Row argmax:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
