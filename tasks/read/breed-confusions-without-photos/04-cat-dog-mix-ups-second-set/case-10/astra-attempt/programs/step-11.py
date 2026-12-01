# WHY: Save the score matrix for the inferred map; do not alter any supplied weights.
import numpy as np
mapping=np.array([0,1,2,3,5,4,6,7],dtype=int)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Predicted units by listed breed:",mapping.tolist())
print("Schema:",S.shape,S.dtype,"finite:",bool(np.isfinite(S).all()))
