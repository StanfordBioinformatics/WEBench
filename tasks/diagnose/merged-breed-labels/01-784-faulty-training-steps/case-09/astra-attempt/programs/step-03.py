# WHY: Encode the inferred label mapping; only group C is merged, into unit 4.
import numpy as np
M = np.eye(12, dtype=np.float64)
for c in [3, 4, 6, 9]:
    M[c, :] = 0.0
    M[c, 4] = 1.0
assert M.shape == (12, 12)
assert M.dtype == np.float64
assert np.all((M == 0.0) | (M == 1.0))
assert np.all(M.sum(axis=1) == 1.0)
np.savez("/work/answer.npz", M=M)
print("Training-label mapping:", np.argmax(M, axis=1).tolist())
