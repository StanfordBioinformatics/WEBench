# WHY: Compute K, check for collinear rows, compute sigma0 and its eigenvalues, and test the rank of the v1 constraint matrix.
import numpy as np
from scipy.stats import norm
from scipy.linalg import lstsq, null_space

W1 = W['W1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']
W2 = W['W2']
b2 = W['b2']
m2 = W['m2']
v2 = W['v2']
g2 = W['g2']
be2 = W['be2']

n_in = 12
n_h = 48
n_out = 96

# Compute K
K = (1.0 / np.sqrt(v1[:, None])) * W1  # 48x12

# Check for collinear rows by computing pairwise cosine similarities
# Normalize each row to unit length (Euclidean)
K_norm = np.sqrt(np.sum(K**2, axis=1, keepdims=True))
K_unit = K / K_norm
# Compute absolute dot products
dot_abs = np.abs(K_unit @ K_unit.T)
# Set diagonal to 0
np.fill_diagonal(dot_abs, 0)
max_dot = np.max(dot_abs)
print("Max absolute cosine between K rows:", max_dot)
# Find pairs with cosine close to 1
indices = np.where(dot_abs > 0.9999)
print("Number of pairs with cosine > 0.9999:", len(indices[0]))
if len(indices[0]) > 0:
    for i, j in zip(indices[0][:5], indices[1][:5]):
        print(f"  ({i},{j}): {dot_abs[i,j]:.6f}")

# Build linear system for v1: A sigma_vec = v1
# lower triangular indices
lt_idx = {}
k = 0
for a in range(n_in):
    for b in range(a+1):
        lt_idx[(a,b)] = k
        k += 1
num_lt = k
A = np.zeros((n_h, num_lt))
for i in range(n_h):
    for a in range(n_in):
        for b in range(a+1):
            if a == b:
                A[i, lt_idx[(a,b)]] = W1[i,a] * W1[i,b]
            else:
                A[i, lt_idx[(a,b)]] = 2 * W1[i,a] * W1[i,b]

# Particular solution
sigma0_lt, res, rank_A, s = lstsq(A, v1)
print("Rank of A:", rank_A)
print("Residual norm:", np.linalg.norm(A @ sigma0_lt - v1))

# Nullspace
N_lt = null_space(A)
dim_null = N_lt.shape[1]
print("Nullspace dimension:", dim_null)

# Build Sigma0 from sigma0_lt
def sigma_lt_to_Sigma(sigma_lt):
    Sigma = np.zeros((n_in, n_in))
    for (a,b), idx in lt_idx.items():
        Sigma[a,b] = sigma_lt[idx]
        if a != b:
            Sigma[b,a] = sigma_lt[idx]
    return Sigma

Sigma0 = sigma_lt_to_Sigma(sigma0_lt)
eigvals0 = np.linalg.eigvalsh(Sigma0)
print("Eigenvalues of Sigma0: min={:.6f}, max={:.6f}".format(eigvals0.min(), eigvals0.max()))
print("Is Sigma0 PD?", np.all(eigvals0 > 0))
