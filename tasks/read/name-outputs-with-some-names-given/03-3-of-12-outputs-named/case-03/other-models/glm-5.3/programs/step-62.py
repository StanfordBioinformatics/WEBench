# WHY: Split 24 decisive probes into 2 files (16 + 8) for EXECUTE.
import numpy as np
X = np.load('/work/in_decisive.npy')
np.save('/work/dec_0.npy', X[:16])
np.save('/work/dec_1.npy', X[16:])
print("saved", X[:16].shape, X[16:].shape)
