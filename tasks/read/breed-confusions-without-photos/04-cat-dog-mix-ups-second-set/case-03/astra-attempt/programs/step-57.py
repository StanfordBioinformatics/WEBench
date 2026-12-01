# WHY: Encode the inferred confusion map as the required score matrix.
# This changes no network weights and performs no fitting.
import numpy as np
mapping=np.array([0,4,2,3,1,7,6,5])
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez("/work/answer.npz",S=S)
print("Saved /work/answer.npz")
print("Row argmax:",S.argmax(axis=1).tolist())
print("Shape/dtype/finite:",S.shape,S.dtype,np.isfinite(S).all())
