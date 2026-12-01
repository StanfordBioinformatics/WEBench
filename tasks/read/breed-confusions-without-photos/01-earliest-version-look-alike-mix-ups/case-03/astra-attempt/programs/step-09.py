# WHY: Save the inferred confusion map as the required finite float64 score matrix.
import numpy as np
mapping=np.array([3,5,4,0,2,1,6,7],dtype=int)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Row argmax:",np.argmax(S,axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
