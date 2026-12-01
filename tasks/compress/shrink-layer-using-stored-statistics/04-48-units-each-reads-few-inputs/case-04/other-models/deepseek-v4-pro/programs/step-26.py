# WHY: Check the off-diagonal entries of C0 for absolute value 1.
import numpy as np
from scipy.linalg import null_space

W1 = W['W1']
v1 = W['v1']

n = 12
p = 48

# Compute particular Sigma0
triu_idx = np.triu_indices(n)
A = np.zeros((p, len(triu_idx[0])))
for i in range(p):
    w = W1[i]
    for j, (k, l) in enumerate(zip(triu_idx[0], triu_idx[1])):
        if k == l:
            A[i, j] = w[k]**2
        else:
            A[i, j] = 2 * w[k] * w[l]
alpha_particular, _, _, _ = np.linalg.lstsq(A, v1, rcond=None)
def vec_to_sym(v):
    S = np.zeros((n,n))
    S[triu_idx] = v
    S = S + S.T - np.diag(np.diag(S))
    return S
Sigma0 = vec_to_sym(alpha_particular)
C0 = W1 @ Sigma0 @ W1.T
C0 = C0 / np.sqrt(v1[:, None] * v1[None, :])

# Extract off-diagonals
off_mask = ~np.eye(p, dtype=bool)
off_vals = C0[off_mask]
print("Min off-diagonal:", np.min(off_vals))
print("Max off-diagonal:", np.max(off_vals))
print("Number with |r| >= 0.9999:", np.sum(np.abs(off_vals) >= 0.9999))
print("Number with |r| >= 0.999:", np.sum(np.abs(off_vals) >= 0.999))
# Also check if any are exactly 1 or -1 within tolerance
print("Number with r >= 1 - 1e-12:", np.sum(off_vals >= 1 - 1e-12))
print("Number with r <= -1 + 1e-12:", np.sum(off_vals <= -1 + 1e-12))
