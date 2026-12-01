# WHY: Encode the breed-to-unit map inferred from weight-Gram, spectral, and brightness-polarity analyses.
import numpy as np
mapping=np.array([4,1,0,7,5,2,6,3],dtype=int)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),mapping]=1.0
np.savez('/work/answer.npz',S=S)
original=np.load('/work/weights.npz')
assert all(np.array_equal(np.asarray(W[k]),original[k]) for k in W)
assert S.shape==(8,8) and S.dtype==np.float64 and np.isfinite(S).all()
print("Row maxima:",S.argmax(axis=1).tolist())
print("Supplied weights unchanged.")
