# WHY: Encode the inferred breed-to-output map as the required float64 score matrix.
import numpy as np
mapping=np.array([5,2,4,6,7,3,0,1],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Row argmax:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
