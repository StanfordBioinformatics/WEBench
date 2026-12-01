# WHY: Final verification of the candidate weights before submission.
import numpy as np

# Load candidate
cand = np.load('/work/answer.npz')
print("Keys:", list(cand.keys()))
U = cand['U']
V = cand['V']
b = cand['b']
print("U shape:", U.shape, "dtype:", U.dtype)
print("V shape:", V.shape, "dtype:", V.dtype)
print("b shape:", b.shape, "dtype:", b.dtype)
print("U max:", np.max(np.abs(U)))
print("V max:", np.max(np.abs(V)))
print("b max:", np.max(np.abs(b)))
print("Any non-finite:", not np.all(np.isfinite(U)), not np.all(np.isfinite(V)), not np.all(np.isfinite(b)))
# Check rank by SVD of U V?
combined = U @ V
print("Shape of U V:", combined.shape)
print("Rank of U V:", np.linalg.matrix_rank(combined))
# Should be <= 12
