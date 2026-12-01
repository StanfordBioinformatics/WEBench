# WHY: Write the score matrix for the weight-inferred map and verify that supplied weights remain unchanged.
import numpy as np
f=np.array([4,1,2,3,0,7,6,5],dtype=int)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
D=np.load("/work/weights_copy.npz")
print("Supplied arrays unchanged:",all(np.array_equal(np.asarray(W[k]),D[k]) for k in W))
print("Predicted units:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",bool(np.isfinite(S).all()))
