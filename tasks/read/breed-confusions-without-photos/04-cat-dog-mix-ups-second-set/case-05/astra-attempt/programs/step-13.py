# WHY: Write the selected breed-to-output map as the required finite float64 score matrix, without modifying any weights.
import numpy as np
f=np.array([2,0,7,6,5,3,4,1],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez('/work/answer.npz',S=S)
print("File: /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
