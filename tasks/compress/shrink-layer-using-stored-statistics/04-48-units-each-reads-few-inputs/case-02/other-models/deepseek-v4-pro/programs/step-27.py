# WHY: Debug the error: check R0 values and test Phi2_cdf on boundary cases.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space

# Load weights
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

a = g1
alpha_vec = be1 / g1

# Particular Sigma
idx = np.triu_indices(12)
A_mat = np.zeros((48, 78))
for i in range(48):
    for k, (p, q) in enumerate(zip(*idx)):
        if p == q:
            A_mat[i, k] = W1[i, p] * W1[i, q]
        else:
            A_mat[i, k] = 2 * W1[i, p] * W1[i, q]
S0, _, _, _ = np.linalg.lstsq(A_mat, v1, rcond=None)

def vec_to_sym(vec):
    Sigma = np.zeros((12,12))
    Sigma[idx] = vec
    Sigma = Sigma + Sigma.T - np.diag(np.diag(Sigma))
    return Sigma

Sigma0 = vec_to_sym(S0)
C1_0 = W1 @ Sigma0 @ W1.T
std1 = np.sqrt(v1)
R0 = C1_0 / np.outer(std1, std1)
print("R0 diagonal min/max:", np.min(np.diag(R0)), np.max(np.diag(R0)))
off_diag = R0[~np.eye(48, dtype=bool)]
print("R0 off-diagonal min/max:", off_diag.min(), off_diag.max())
print("Any NaN in R0?", np.any(np.isnan(R0)))
print("Any Inf?", np.any(np.isinf(R0)))

# Clip R0
Rc = np.clip(R0, -1+1e-12, 1-1e-12)
print("After clip, diag min/max:", np.min(np.diag(Rc)), np.max(np.diag(Rc)))
print("Off-diag min/max:", Rc[~np.eye(48, dtype=bool)].min(), Rc[~np.eye(48, dtype=bool)].max())

# Test Phi2_cdf with various rho including 1-1e-12
def Phi2_cdf(alpha, beta, rho):
    if rho >= 1 - 1e-12:
        return norm.cdf(min(alpha, beta))
    if rho <= -1 + 1e-12:
        if alpha < -beta:
            return 0.0
        else:
            return max(0.0, norm.cdf(alpha) - norm.cdf(-beta))
    return multivariate_normal(mean=[0.,0.], cov=[[1., rho], [rho, 1.]]).cdf([alpha, beta])

test_rhos = [0.5, -0.5, 0.0, 1.0, -1.0, 1-1e-12, -1+1e-12, 0.9999999999]
for rho in test_rhos:
    try:
        val = Phi2_cdf(0.3, -0.2, rho)
        print(f"rho={rho:.12f}: Phi2={val:.10f}")
    except Exception as e:
        print(f"rho={rho:.12f}: Error: {e}")

# Also test E_relu_relu for those rhos
def E_relu_relu(alpha, beta, rho):
    if rho >= 1 - 1e-12:
        return E_relu_relu_generic(alpha, beta, 1 - 1e-12)
    if rho <= -1 + 1e-12:
        return E_relu_relu_generic(alpha, beta, -1 + 1e-12)
    return E_relu_relu_generic(alpha, beta, rho)

def E_relu_relu_generic(alpha, beta, rho):
    s = np.sqrt(1 - rho**2)
    L = Phi2_cdf(alpha, beta, rho)
    phi_a = norm.pdf(alpha)
    phi_b = norm.pdf(beta)
    A_val = (beta - rho * alpha) / s
    B_val = (alpha - rho * beta) / s
    Phi_A = norm.cdf(A_val)
    Phi_B = norm.cdf(B_val)
    term1 = L * (rho + alpha * beta)
    term2 = alpha * phi_b * Phi_B
    term3 = beta * phi_a * Phi_A
    term4 = s * phi_b * norm.pdf(B_val)
    return term1 + term2 + term3 + term4

for rho in test_rhos:
    try:
        val = E_relu_relu(0.3, -0.2, rho)
        print(f"E_relu_relu rho={rho:.12f}: {val:.10f}")
    except Exception as e:
        print(f"E_relu_relu rho={rho:.12f}: Error: {e}")
