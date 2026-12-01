# WHY: Encode the selected weight-derived confusion map in the required score-matrix format.
import numpy as np
mapping=np.array([0,1,2,4,7,3,6,5],dtype=int)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Row argmax:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
