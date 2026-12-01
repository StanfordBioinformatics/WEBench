# WHY: Precompute all necessary data for the optimization and save to /work/ for later use.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space

W1 = W['W1']
b1 = W['b1']
m1 = W['m1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']
W2 = W['W2']
b2 = W['b2']
m2 = W['m2']
v2 = W['v2']
g2 = W['g2']
be2 = W['be2']

n = 12
p = 48
q = 96

# Marginal parameters
sigma_h = np.abs(g1)
a = be1 / sigma_h

def relu_mean(a):
    return a * norm.cdf(a) + norm.pdf(a)

def relu_second_moment(a):
    return (a**2 + 1) * norm.cdf(a) + a * norm.pdf(a)

mu_h_marg = sigma_h * relu_mean(a)
var_h_marg = sigma_h**2 * (relu_second_moment(a) - relu_mean(a)**2)

# Linear map from upper triangular Sigma to v1
triu_idx = np.triu_indices(n)
A_mat = np.zeros((p, len(triu_idx[0])))
for i in range(p):
    w = W1[i]
    for j, (k, l) in enumerate(zip(triu_idx[0], triu_idx[1])):
        if k == l:
            A_mat[i, j] = w[k]**2
        else:
            A_mat[i, j] = 2 * w[k] * w[l]

# Particular solution
alpha_particular = np.linalg.lstsq(A_mat, v1, rcond=None)[0]

def vec_to_sym(v):
    S = np.zeros((n, n))
    S[triu_idx] = v
    S = S + S.T - np.diag(np.diag(S))
    return S

Sigma0 = vec_to_sym(alpha_particular)

# Nullspace basis
N_mat = null_space(A_mat)  # 78 x 57
num_beta = N_mat.shape[1]

# Convert each column to symmetric matrix
N_basis = []
for k in range(num_beta):
    N_basis.append(vec_to_sym(N_mat[:, k]))

# Precompute C0 and C_k
C0 = W1 @ Sigma0 @ W1.T
C0 = C0 / np.sqrt(v1[:, None] * v1[None, :])

Ck_list = []
for k in range(num_beta):
    Ck = W1 @ N_basis[k] @ W1.T
    Ck = Ck / np.sqrt(v1[:, None] * v1[None, :])
    Ck_list.append(Ck)

# Sign matrix for correlations
Sgn = np.sign(g1[:, None] * g1[None, :])

# Indices for off-diagonals (upper triangle)
iu = np.triu_indices(p, k=1)
num_pairs = len(iu[0])

# Precompute a_i, a_k, sigma_i, sigma_k for each pair
a_i = a[iu[0]]
a_k = a[iu[1]]
sigma_i = sigma_h[iu[0]]
sigma_k = sigma_h[iu[1]]
mu_i_marg = mu_h_marg[iu[0]]
mu_k_marg = mu_h_marg[iu[1]]

# Precompute C0_off and Ck_off for each pair
C0_off = C0[iu]
Ck_off = np.array([Ck[iu] for Ck in Ck_list])  # (num_beta, num_pairs)

# Save all needed arrays
np.savez('/work/precomp.npz',
         W1=W1, b1=b1, m1=m1, v1=v1, g1=g1, be1=be1,
         W2=W2, b2=b2, m2=m2, v2=v2, g2=g2, be2=be2,
         triu_idx=triu_idx,
         Sigma0=Sigma0, N_mat=N_mat, num_beta=num_beta,
         C0=C0, Ck_list=np.array(Ck_list),
         Sgn=Sgn,
         iu=iu, a_i=a_i, a_k=a_k, sigma_i=sigma_i, sigma_k=sigma_k,
         mu_i_marg=mu_i_marg, mu_k_marg=mu_k_marg,
         C0_off=C0_off, Ck_off=Ck_off,
         mu_h_marg=mu_h_marg, var_h_marg=var_h_marg)

print("Precomputation saved. num_beta =", num_beta)
