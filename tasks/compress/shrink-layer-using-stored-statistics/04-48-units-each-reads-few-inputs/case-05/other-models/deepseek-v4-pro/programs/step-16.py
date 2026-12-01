# WHY: Assume Sigma is diagonal, solve for D from v1, then compute M_h and predicted v2, compare to given v2.
import numpy as np
from scipy.stats import norm, multivariate_normal
from numpy.linalg import lstsq

W1 = W['W1']
v1 = W['v1']
g1 = W['g1']
be1 = W['be1']
W2 = W['W2']
b2 = W['b2']
m2 = W['m2']
v2 = W['v2']

# Solve for D in v1_i = sum_k W1[i,k]^2 D_k
# Actually v1_i = (W1 D W1^T)_{ii} = sum_k W1[i,k]^2 D_k if D diagonal.
# Build matrix A_diag: shape 48x12, A_diag[i,k] = W1[i,k]**2
A_diag = W1**2
D_diag, res, rank, s = lstsq(A_diag, v1)
print("D diagonal:", D_diag)
print("Residual norm:", np.linalg.norm(A_diag @ D_diag - v1))
print("Max residual:", np.max(np.abs(A_diag @ D_diag - v1)))

# Check if D_diag are positive
print("D min:", D_diag.min())

# Compute mu from m1
b1 = W['b1']
m1 = W['m1']
mu = lstsq(W1, m1 - b1)[0]
print("mu:", mu)

# Now construct Sigma as diagonal with D_diag
Sigma_diag = np.diag(D_diag)
# Compute C_z1 = W1 @ Sigma_diag @ W1.T
C_z1 = W1 @ Sigma_diag @ W1.T
v1_pred = np.diag(C_z1)
print("v1_pred vs v1 max diff:", np.max(np.abs(v1_pred - v1)))

# Compute R = correlation matrix
std_z1 = np.sqrt(v1)
R = C_z1 / np.outer(std_z1, std_z1)

# Check if R is positive definite (it should be)
eigvals = np.linalg.eigvalsh(R)
print("R min eig:", eigvals.min())

# Compute a_i = be1_i / g1_i
a = be1 / g1  # shape 48

# Now compute M_h = E[h h^T] where h_i = g1_i * relu(w_i), w ~ N(a, R)
# We'll compute the second moment matrix S = E[relu(w) relu(w)^T] (48x48)
# Then M_h = diag(g1) @ S @ diag(g1)

# We need to compute S_{i,j} = E[ max(0, w_i) max(0, w_j) ] where w_i ~ N(a_i, 1), corr = R_{i,j}
# Use formula for M with thresholds c_i = -a_i, c_j = -a_j, rho = R_{i,j}
# S_{i,j} = M(c_i, c_j, rho)
# where M = I11 - c_i I01 - c_j I10 + c_i c_j I00

def compute_I00_I10_I01_I11(c_i, c_j, rho):
    # c_i, c_j thresholds for (X - c_i)_+ (X - c_j)_+ with X,Y ~ N(0,1; rho)
    # We need I00 = P(X>c_i, Y>c_j), etc.
    s = np.sqrt(1 - rho**2)
    # I00
    I00 = multivariate_normal.cdf([-c_i, -c_j], mean=[0,0], cov=[[1, rho], [rho, 1]])
    # I10 = E[ X I(X>c_i, Y>c_j) ]
    # formulas from before:
    Phi_rho_c_i_c_j = norm.cdf( (rho * c_i - c_j) / s )
    Phi_rho_c_j_c_i = norm.cdf( (rho * c_j - c_i) / s )
    I10 = norm.pdf(c_i) * Phi_rho_c_i_c_j + rho * norm.pdf(c_j) * Phi_rho_c_j_c_i
    I01 = norm.pdf(c_j) * Phi_rho_c_j_c_i + rho * norm.pdf(c_i) * Phi_rho_c_i_c_j
    # I11
    phi2 = 1/(2*np.pi*s) * np.exp( - (c_i**2 - 2*rho*c_i*c_j + c_j**2) / (2*s**2) )
    I11 = rho * I00 + rho * c_i * norm.pdf(c_i) * Phi_rho_c_i_c_j + rho * c_j * norm.pdf(c_j) * Phi_rho_c_j_c_i + (1 - rho**2) * phi2
    return I00, I10, I01, I11

def M(c_i, c_j, rho):
    I00, I10, I01, I11 = compute_I00_I10_I01_I11(c_i, c_j, rho)
    return I11 - c_i * I01 - c_j * I10 + c_i * c_j * I00

# Compute S matrix
n_h = 48
c = -a  # thresholds
S = np.zeros((n_h, n_h))
for i in range(n_h):
    for j in range(i, n_h):
        rho = R[i,j]
        val = M(c[i], c[j], rho)
        S[i,j] = val
        S[j,i] = val

# Also compute E[relu(w)] for mean of h
E_relu_w = a * norm.cdf(a) + norm.pdf(a)  # since mu=a, sigma=1
E_h = g1 * E_relu_w

# Check E_h matches earlier
print("E_h max diff from earlier:", np.max(np.abs(E_h - (g1 * (a * norm.cdf(a) + norm.pdf(a))))))

# Compute M_h = diag(g1) @ S @ diag(g1)
M_h = np.diag(g1) @ S @ np.diag(g1)
# Cov_h = M_h - np.outer(E_h, E_h)

# Compute predicted v2: v2_pred_j = (W2 M_h W2^T)_{jj} + 2 * b2_j (W2 E_h)_j + b2_j^2 - m2_j^2? Actually variance of z2_j = Var(W2_j h + b2_j) = W2_j Cov_h W2_j^T.
Cov_h = M_h - np.outer(E_h, E_h)
v2_pred = np.sum((W2 @ Cov_h) * W2, axis=1)  # diag(W2 Cov_h W2^T)
# Also could compute directly: for each j, v2_pred[j] = W2[j] @ Cov_h @ W2[j]
print("v2_pred vs v2 max diff:", np.max(np.abs(v2_pred - v2)))
print("v2_pred relative diff:", np.max(np.abs(v2_pred - v2) / v2))
