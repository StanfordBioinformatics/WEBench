# WHY: Encode the inferred breed-to-unit map as the required finite float64 score matrix, without changing any network weights.
import numpy as np
mapping=np.array([0,5,6,3,4,2,1,7],dtype=int)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez('/work/answer.npz',S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
