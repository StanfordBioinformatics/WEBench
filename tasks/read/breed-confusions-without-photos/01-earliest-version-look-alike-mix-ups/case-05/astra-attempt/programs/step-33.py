# WHY: Encode the manually inferred confusion map directly, without fitting
# any parameters or modifying supplied weights.
import numpy as np
mapping=np.array([5,2,1,3,4,0,6,7],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Row argmax:",np.argmax(S,axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
