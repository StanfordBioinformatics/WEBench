# WHY: Write the inferred breed-to-output mapping as the required float64 score matrix, without modifying any network weights.
import numpy as np
mapping=np.array([0,4,3,2,1,5,6,7])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Mapping:",mapping.tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
