# WHY: Build flipped versions of the 8 group-like probes (set 2b) to test, through EXECUTE, whether the within-group contrasts of candidate Y2 are stable under horizontal flips (a sanity check that the contrasts reflect image content rather than noise). Inputs only.
import numpy as np
Xb = np.load('/work/probes2b.npy').reshape(8,3,64,64)
Xf = Xb[:,:,:,::-1]
X = np.concatenate([Xb, Xf]).reshape(16,-1)
np.save('/work/probes2b_flip.npy', X)
print(X.shape, np.abs(Xb - Xf[:,:,:,::-1]).max())
