# WHY: Write the selected weight-derived confusion-map hypothesis in the required format.
import numpy as np
mapping=np.array([1,0,4,3,2,6,5,7],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Row argmax:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
