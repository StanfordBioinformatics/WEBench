# WHY: Encode the inferred confusion map as the required finite float64 score matrix, without changing any weights.
import numpy as np
mapping=np.array([5,1,2,3,4,0,7,6])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Row argmax:",S.argmax(axis=1).tolist())
print("Schema:",S.shape,S.dtype,"finite:",bool(np.isfinite(S).all()))
