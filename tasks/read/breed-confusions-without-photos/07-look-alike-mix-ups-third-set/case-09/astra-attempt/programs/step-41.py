# WHY: Encode the stated inferred map directly; no optimization or fitting is performed.
import numpy as np
mapping=np.array([0,1,7,3,4,2,5,6],dtype=np.int64)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row winners:",S.argmax(axis=1).tolist())
print("Shape:",S.shape,"dtype:",S.dtype,"finite:",np.isfinite(S).all())
