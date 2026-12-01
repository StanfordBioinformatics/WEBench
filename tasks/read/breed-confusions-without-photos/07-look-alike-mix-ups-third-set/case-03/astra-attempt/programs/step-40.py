# WHY: Encode the inferred confusion map as the required finite float64 score matrix.
import numpy as np
mapping=np.array([3,0,6,4,1,5,2,7])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Row maxima:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",np.isfinite(S).all())
