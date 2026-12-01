# WHY: Verify answer.npz schema (exact shapes, dtypes, finite, magnitudes) for candidate A.
import numpy as np
A = np.load('/work/answer.npz')
for k in ['U1','V1','U2','V2']:
    X = A[k]
    print(k, X.shape, X.dtype, "finite:", np.isfinite(X).all(), "max|x|:", np.abs(X).max())
print("keys:", sorted(A.files))
