# WHY: Check the sensitivity of the error to changes in t (the nullspace parameters) that keep v2_pred close to v2, while maintaining positive definiteness of Sigma.
import numpy as np
from scipy.stats import norm, multivariate_normal
from scipy.linalg import null_space, sqrtm
from scipy.optimize import minimize
import time

# Load weights
W1 = W['W1']; b1 = W['b1']; m1 = W['m1']; v1 = W['v1']
g1 = W['g1']; be1 = W['be1']
W2 = W['W2']; b2 = W['b2']; m2 = W['m2']; v2 = W['v2']; g2 = W['g2']

n_h = 48
n_out = 96

# Precompute constants
a = g1
alpha_vec = be1 / g1
aa = np.outer(a, a)

def E_relu(alpha):
    return alpha * norm.cdf(alpha) + norm.pdf(alpha)

def Var_relu(alpha):
    E = E_relu(alpha)
    E2 = (alpha**2 + 1) * norm.cdf(alpha) + alpha * norm.pdf(alpha)
    return E2 - E**2

Eh_marg = a * E_relu(alpha_vec)
Varh_marg = a**2 * Var_relu(alpha_vec)
Phi_diag = norm.cdf(alpha_vec)

# Particular Sigma and nullspace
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
N = null_space(A_mat)  # 78 x 56

# R0 and R_k basis
std1 = np.sqrt(v1)
C1_0 = W1 @ Sigma0 @ W1.T
R0 = C1_0 / np.outer(std1, std1)
R0 = np.clip(R0, -1+1e-12, 1-1e-12)

R_k_array = np.zeros((N.shape[1], n_h, n_h))
for k in range(N.shape[1]):
    N_mat = vec_to_sym(N[:, k])
    C1_k = W1 @ N_mat @ W1.T
    R_k_array[k] = C1_k / np.outer(std1, std1)

# Robust bivariate CDF
def Phi2_cdf(alpha, beta, rho):
    if rho >= 1 - 1e-12:
        return norm.cdf(min(alpha, beta))
    if rho <= -1 + 1e-12:
        if alpha < -beta:
            return 0.0
        else:
            return max(0.0, norm.cdf(alpha) - norm.cdf(-beta))
    return multivariate_normal.cdf([alpha, beta], mean=[0.,0.], cov=[[1., rho], [rho, 1.]], allow_singular=True)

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

def compute_Cov_h(R):
    Cov_h = np.zeros((n_h, n_h))
    Rc = np.clip(R, -1+1e-12, 1-1e-12)
    for p in range(n_h):
        Cov_h[p, p] = Varh_marg[p]
        for q in range(p+1, n_h):
            rho = Rc[p, q]
            E_hh = aa[p, q] * E_relu_relu(alpha_vec[p], alpha_vec[q], rho)
            Cov_h[p, q] = E_hh - Eh_marg[p] * Eh_marg[q]
            Cov_h[q, p] = Cov_h[p, q]
    return Cov_h

# Load our fixed U,V
cand = np.load('/work/answer_opt.npz')
U_opt = cand['U']
V_opt = cand['V']
b_opt = cand['b']

E_mat = U_opt @ V_opt - W2  # 96x48
Dsqrt = g2 / np.sqrt(v2)

# Function to compute error for a given t
def compute_error(t):
    R = R0 + np.tensordot(t, R_k_array, axes=1)
    Cov_h = compute_Cov_h(R)
    L = sqrtm(Cov_h)
    L = np.real(L)
    # error = || D^{1/2} E L ||_F^2
    temp = Dsqrt[:, None] * (E_mat @ L)
    err = np.sum(temp**2)
    return err

# Function to compute v2_pred for a given t
def compute_v2_pred(t):
    R = R0 + np.tensordot(t, R_k_array, axes=1)
    Cov_h = compute_Cov_h(R)
    v2_pred = np.diag(W2 @ Cov_h @ W2.T)
    return v2_pred

# Function to check positive definiteness of Sigma
def min_eig_Sigma(t):
    S = S0 + N @ t
    Sigma = vec_to_sym(S)
    eigvals = np.linalg.eigvalsh(Sigma)
    return eigvals.min()

# Load the previously optimized t_opt (we need to recompute it quickly)
# We'll run a short optimization to get a good t (matching v2) and then evaluate error.
# But we already have a good t from earlier? We didn't save it. Let's just use the t that we got from the 500-iteration optimization (we don't have the variable). 
# We can run a quick optimization again to get a good t, but we can also just evaluate error at t=0 and at the t that we find by minimizing v2 mismatch again.
# Actually, we can use the fact that our U,V were computed using Cov_h_opt from that t_opt. So we need that t_opt to compute the error under the same Cov_h. 
# Let's re-run the optimization to get a t that matches v2 (this time we don't need many iterations, just to get the t).
# We'll do a quick L-BFGS-B starting from t=0, with maxiter=1000 maybe.

# But we already ran 500 iter and got f=2.9e-8. Let's just start from zero and run 500 iter again? That took ~1500 seconds earlier. We might not have enough time.
# Instead, we can use the t that we saved implicitly in the answer? No, answer only has U,V,b.

# We can estimate the worst-case error by sampling random t directions that maintain positive definiteness and small v2 mismatch, and see the error range.
# Let's do that: we'll generate random directions in the nullspace, scale them to keep Sigma positive definite and v2 mismatch reasonable, and compute error.

np.random.seed(123)
n_samples = 50
errors = []
v2_mismatch = []
min_eigs = []
for i in range(n_samples):
    # random direction in nullspace
    t = np.random.randn(N.shape[1]) * 0.1  # small steps
    # check min eig of Sigma
    me = min_eig_Sigma(t)
    if me <= 0:
        # shrink t until positive definite
        t *= 0.5
        me = min_eig_Sigma(t)
        # if still non-positive, skip
        if me <= 1e-8:
            continue
    v2_pred = compute_v2_pred(t)
    err = compute_error(t)
    mismatch = np.sum((v2_pred - v2)**2)
    errors.append(err)
    v2_mismatch.append(mismatch)
    min_eigs.append(me)
    print(f"Sample {i}: min_eig={me:.6f}, v2_mse={mismatch:.6g}, error={err:.6f}, rel_error={err/np.sum(g2**2):.6f}")

if errors:
    print("\nSummary:")
    print("Relative error: min={:.6f}, max={:.6f}, mean={:.6f}".format(
        min(errors)/np.sum(g2**2), max(errors)/np.sum(g2**2), np.mean(errors)/np.sum(g2**2)))
